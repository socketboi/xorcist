"""Compare the five remap capture boundaries against the CPU fixture."""

import argparse
import json
from pathlib import Path


def compare(expected: bytes, actual: bytes) -> dict:
    if len(expected) != len(actual):
        raise ValueError(f"capture lengths differ ({len(expected)} and {len(actual)})")
    changed = [i for i, (left, right) in enumerate(zip(expected, actual)) if left != right]
    result = {"bytes": len(expected), "mismatches": len(changed)}
    if changed:
        i = changed[0]
        result.update(first_byte=i, expected=expected[i], actual=actual[i])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--native-order", action="store_true", help="compare D32 bits without a BGRA view swizzle")
    args = parser.parse_args()

    def load(name: str) -> bytes:
        return (args.capture / f"{args.step}-{name}.bin").read_bytes()

    input_bytes = load("oracle-linear")
    tiled = load("oracle")
    after_retile = load("after-retile")
    slice_size = len(tiled) // 2
    reader = load("reader-input")[:slice_size]
    expected = load("projected")
    linear = load("reader-linear")[:len(expected)]
    sample = load("sample")
    sampled_rgba = bytearray(sample)
    if not args.native_order:
        sampled_rgba[0::4] = sample[2::4]
        sampled_rgba[2::4] = sample[0::4]
    comparisons = {
        "before-retile": compare(input_bytes, load("before-retile")),
        "after-retile": compare(tiled, after_retile),
        "cpu-alias": compare(tiled, load("cpu-publication")),
        "reader-input": compare(tiled[slice_size:], reader),
        "reader-detile": compare(expected, linear),
        "sample-vs-detile": compare(linear, sampled_rgba),
        "sample-vs-oracle": compare(expected, sampled_rgba),
    }
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
