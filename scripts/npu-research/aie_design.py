"""Compile-only IRON designs for the bounded XG tile and RGB error reduction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from psnr import outside_checkout


FRAMES = 8
CHANNELS = 1024
PAIRS = FRAMES * (FRAMES - 1) // 2
BLOCKS = 32
WORKERS = 4
DETILE_WORDS = 1024
DETILE_TILES = 64
BULK_XOR = 0xD34F6A2B

CLEAR = """extern "C" void clear_scores(int* out) {
    for (int pair = 0; pair < 28; ++pair) out[pair] = 0;
}"""

ACCUMULATE = """extern "C" void accumulate_scores(const unsigned char* pixels, int* out) {
    int pair = 0;
    for (int left = 1; left < 8; ++left) {
        for (int right = 0; right < left; ++right) {
            int sum = 0;
            for (int x = 0; x < 1024; ++x) {
                const int d = int(pixels[left * 1024 + x]) - int(pixels[right * 1024 + x]);
                sum += d * d;
            }
            out[pair++] += sum;
        }
    }
}"""


def detile_source(words):
    indices = ", ".join(map(str, words))
    return f"""extern "C" void gather_tile(const unsigned* tiled, unsigned* linear) {{
    static const unsigned short offset[] = {{ {indices} }};
    for (unsigned i = 0; i < 1024; ++i) linear[i] = tiled[offset[i]];
}}"""


def make_psnr():
    import aie.iron as iron
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.helpers.taplib import TensorAccessPattern

    @iron.jit(use_cache=False)
    def psnr_scores(a: In, b: Out):
        tile = np.ndarray[(FRAMES * CHANNELS,), np.dtype[np.uint8]]
        pairs = np.ndarray[(PAIRS,), np.dtype[np.int32]]
        input_type = np.ndarray[(WORKERS * BLOCKS * FRAMES * CHANNELS,), np.dtype[np.uint8]]
        output_type = np.ndarray[(WORKERS * PAIRS,), np.dtype[np.int32]]
        inputs = [ObjectFifo(tile, name=f"pixels{w}") for w in range(WORKERS)]
        outputs = [ObjectFifo(pairs, name=f"scores{w}") for w in range(WORKERS)]
        clear = ExternalFunction("clear_scores", arg_types=[pairs], source_string=CLEAR)
        accumulate = ExternalFunction("accumulate_scores", arg_types=[tile, pairs], source_string=ACCUMULATE)

        def core(src, dst, zero, add):
            scores = dst.acquire(1)
            zero(scores)
            for _ in range_(BLOCKS):
                pixels = src.acquire(1)
                add(pixels, scores)
                src.release(1)
            dst.release(1)

        workers = [Worker(core, [src.cons(), dst.prod(), clear, accumulate])
                   for src, dst in zip(inputs, outputs)]
        source_patterns = TensorAccessPattern.full((WORKERS * BLOCKS * FRAMES * CHANNELS,)).partition(WORKERS)
        result_patterns = TensorAccessPattern.full((WORKERS * PAIRS,)).partition(WORKERS)

        def sequence(a, b, *handles):
            # Issue both directions for every worker before awaiting completion.
            group = TaskGroup()
            for w in range(WORKERS):
                handles[w].fill(a, source_patterns[w], wait=True, group=group)
                handles[WORKERS + w].drain(b, result_patterns[w], wait=True, group=group)
            group.finish()

        rt = Runtime(sequence, [input_type, output_type,
                                *[s.prod() for s in inputs], *[s.cons() for s in outputs]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return psnr_scores


def make_detile(source):
    import aie.iron as iron
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_

    @iron.jit(use_cache=False)
    def detile(a: In, b: Out):
        tile = np.ndarray[(DETILE_WORDS,), np.dtype[np.int32]]
        image = np.ndarray[(DETILE_TILES * DETILE_WORDS,), np.dtype[np.int32]]
        inputs = ObjectFifo(tile, name="tiled")
        outputs = ObjectFifo(tile, name="rows")
        gather = ExternalFunction("gather_tile", arg_types=[tile, tile], source_string=source)

        def core(src, dst, copy):
            for _ in range_(DETILE_TILES):
                tiled = src.acquire(1)
                linear = dst.acquire(1)
                copy(tiled, linear)
                src.release(1)
                dst.release(1)

        def sequence(a, b, src, dst):
            group = TaskGroup()
            src.fill(a, wait=True, group=group)
            dst.drain(b, wait=True, group=group)
            group.finish()

        worker = Worker(core, [inputs.cons(), outputs.prod(), gather])
        rt = Runtime(sequence, [image, image, inputs.prod(), outputs.cons()])
        return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()

    return detile


def make_bulk_xor(words):
    import aie.iron as iron
    from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.helpers.taplib import TensorAccessPattern

    @iron.jit(use_cache=False)
    def bulk_transform(a: In, b: Out):
        tile_words = 1024
        tile = np.ndarray[(tile_words,), np.dtype[np.int32]]
        payload = np.ndarray[(words,), np.dtype[np.int32]]
        inputs = [ObjectFifo(tile, name=f"bulk_in{i}") for i in range(WORKERS)]
        outputs = [ObjectFifo(tile, name=f"bulk_out{i}") for i in range(WORKERS)]
        kernel = ExternalFunction("xor_words", arg_types=[tile, tile], source_string=f"""
extern "C" void xor_words(const unsigned* src, unsigned* dst) {{
    for (unsigned i = 0; i < {tile_words}; ++i) dst[i] = src[i] ^ {BULK_XOR}u;
}}""")
        trips = words // (WORKERS * tile_words)
        patterns = TensorAccessPattern.full((words,)).partition(WORKERS)

        def core(src, dst, copy):
            for _ in range_(trips):
                source = src.acquire(1)
                target = dst.acquire(1)
                copy(source, target)
                src.release(1)
                dst.release(1)

        def sequence(a, b, *handles):
            group = TaskGroup()
            for i, pattern in enumerate(patterns):
                handles[i].fill(a, pattern, wait=True, group=group)
                handles[WORKERS + i].drain(b, pattern, wait=True, group=group)
            group.finish()

        workers = [Worker(core, [src.cons(), dst.prod(), kernel])
                   for src, dst in zip(inputs, outputs)]
        rt = Runtime(sequence, [payload, payload,
                                *[s.prod() for s in inputs], *[s.cons() for s in outputs]])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return bulk_transform


def main():
    from aie.utils.hostruntime.argparse import add_compile_args
    from aie.utils.hostruntime.cli import run_design_cli
    from aie.iron.device import from_name

    parser = argparse.ArgumentParser(description=__doc__)
    add_compile_args(parser)
    parser.add_argument("workload", choices=("psnr", "detile", "bulk"))
    parser.add_argument("--offset-map", type=Path)
    parser.add_argument("--mib", type=int, choices=(1, 4, 16))
    args = parser.parse_args()
    if args.dev != "npu" or not args.xclbin_path or not args.insts_path:
        parser.error("explicit offline Phoenix target required: --dev npu --xclbin-path ... --insts-path ...")
    for path in (args.xclbin_path, args.insts_path, Path.cwd()):
        outside_checkout(Path(path))
    payload_bytes = None
    if args.workload == "detile":
        if args.offset_map is None:
            parser.error("detile requires an XG 4 KiB tile offset map")
        offsets = np.frombuffer(args.offset_map.read_bytes(), dtype="<u4")
        if sorted(offsets.tolist()) != list(range(DETILE_WORDS)):
            parser.error("offset map must permute all 1024 words of one tile")
        design = make_detile(detile_source(offsets))
        layout = sha256(args.offset_map.read_bytes()).hexdigest()
    elif args.workload == "bulk":
        if args.mib is None:
            parser.error("bulk copy requires --mib")
        payload_bytes = args.mib * (1 << 20)
        design = make_bulk_xor(payload_bytes // 4)
        layout = None
    else:
        design = make_psnr()
        layout = None
    columns = WORKERS if layout is None else 1
    run_design_cli(design, args, compile_kwargs={}, device=from_name("npu", n_cols=columns))
    xclbin, instructions = Path(args.xclbin_path), Path(args.insts_path)
    if not xclbin.stat().st_size or instructions.stat().st_size % 4 or not instructions.stat().st_size:
        raise RuntimeError("empty xclbin or invalid instruction stream")
    contract = dict(workload=args.workload, columns=columns, layout=layout, payload_bytes=payload_bytes,
                    xor_mask=BULK_XOR if args.workload == "bulk" else None,
                    xclbin_sha256=sha256(xclbin.read_bytes()).hexdigest(),
                    instructions_sha256=sha256(instructions.read_bytes()).hexdigest())
    xclbin.with_suffix(".json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(f"Compiled {args.workload} for Phoenix, {columns} columns; "
          f"verified xclbin and instruction stream sizes.", flush=True)


if __name__ == "__main__":
    main()
