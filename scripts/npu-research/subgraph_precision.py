"""Finite binary32 witnesses for the ordered Gen9 row recipes from saved profiles."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path
import struct


FUSED = {"v_fma_f32", "v_fmaak_f32", "v_fmamk_f32", "v_fmac_f32"}
SPLIT = {"v_mad_f32", "v_madak_f32", "v_madmk_f32", "v_mac_f32"}
THREE_TERM_MAC = "c2 x2 c1 x1 c0 x0 v_mul_f32 v_mac_f32 v_mac_f32"


def value(bits):
    return Fraction(struct.unpack("<f", struct.pack("<I", bits))[0])


def rounded(x, precision=24):
    """Round an exact rational to a binary significand, ties to even.

    The witnesses use normal finite inputs and intermediates or exact zero.
    The exponent check deliberately rejects a witness outside that domain.
    """
    if not x:
        return x
    magnitude = abs(x)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    power = Fraction(2) ** exponent
    if magnitude < power:
        power /= 2
    step = power / 2 ** (precision - 1)
    index = round(magnitude / step)
    result = index * step
    assert Fraction(2) ** -126 <= result < Fraction(2) ** 128
    return result if x > 0 else -result


def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def execute(recipe, vector, coefficients):
    stack = []
    for token in recipe.split():
        if token.startswith("x"):
            stack.append(vector[int(token[1:])])
        elif token.startswith("c"):
            stack.append(coefficients[int(token[1:])])
        elif token == "+0":
            stack.append(Fraction(0))
        elif token in FUSED | SPLIT:
            a, b, acc = stack[-3:]
            del stack[-3:]
            product = a * b if token in FUSED else rounded(a * b)
            stack.append(rounded(product + acc))
        elif token in ("v_mul_f32", "v_add_f32"):
            b, a = stack.pop(), stack.pop()
            stack.append(rounded(a * b if token == "v_mul_f32" else a + b))
        else:
            raise ValueError(f"outside finite reference domain: {token}")
    result, = stack
    return result


def test_group(recipes):
    assert all(r == THREE_TERM_MAC for r in recipes)
    zero, one = Fraction(0), Fraction(1)
    above, below = value(0x3f800001), value(0x3f7ffffe)
    vec = [one, above, zero]
    row = [-one, below, one]
    # Loss from contracting the first MAC. Test an all-fused candidate as
    # well, whose trailing zero product leaves the residue bit-identical.
    split = execute(recipes[0], vec, row)
    fused = execute(recipes[0].replace("v_mac_f32", "v_fmac_f32"), vec, row)
    assert bits(split) == 0 and bits(fused) == 0xa8800000

    # Every active operand fits even binary16. Changing the accumulation
    # order alone changes the result, regardless of how GEMM tiles are padded.
    vec = [Fraction(4096), one, Fraction(4096)]
    row = [Fraction(4096), one, Fraction(-4096)]
    ordered = execute(recipes[0], vec, row)
    swapped = execute(recipes[0], [vec[0], vec[2], vec[1]], [row[0], row[2], row[1]])
    assert ordered == 0 and swapped == 1
    assert all(rounded(x, 11) == x for x in vec + row)

    vec = [above, zero, zero]
    row = [one, one, one]
    full = execute(recipes[0], vec, row)
    reduced = [execute(recipes[0], [rounded(x, p) for x in vec], row) for p in (11, 8)]
    assert bits(full) == 0x3f800001 and [bits(x) for x in reduced] == [0x3f800000] * 2
    assert above.denominator != 1

    # Model EXEC writes at the subgraph boundary. NaN payload sentinels must
    # retain all bits on inactive lanes, including the high half of wave64.
    mask_checks = 0
    for wave in (32, 64):
        for mask in (0, 1, 1 << (wave - 1), 0x80000001, 0x5555555555555555, (1 << wave) - 1):
            keys = [lane for lane in range(wave) if mask & (1 << lane)]
            old = [[0x7fc08000 + lane * 16 + r for r in range(len(recipes))] for lane in range(wave)]
            output = [row_bits[:] for row_bits in old]
            vectors = [[Fraction(lane + 1), one, zero] for lane in range(wave)]
            for lane in keys:
                output[lane] = [bits(execute(recipe, vectors[lane], row)) for recipe in recipes]
            for lane in range(wave):
                expected = [bits(Fraction(lane + 2))] * len(recipes) if (mask >> lane) & 1 else old[lane]
                assert output[lane] == expected
                mask_checks += 1
    return mask_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranking", type=Path)
    args = parser.parse_args()
    with args.ranking.open(encoding="utf-8-sig", newline="") as profile:
        entries = csv.DictReader((line for line in profile if not line.startswith("#")), delimiter="\t")
        checked = 0
        for entry in entries:
            recipes = entry["recipes"].split(";")
            if not all(recipe == THREE_TERM_MAC for recipe in recipes):
                print(f"outside this differential: {entry['shader']} block {entry['block']}")
                continue
            lanes = test_group(recipes)
            checked += 1
            print(f"{entry['shader']} block {entry['block']} roots {entry['roots']}: "
                  f"split 00000000 vs fused a8800000, ordered 00000000 vs reordered 3f800000, "
                  f"binary32 3f800001 vs FP16/BF16/TF32 3f800000, {lanes} EXEC lane cases")
    if not checked:
        parser.error("no matched mul/mac/mac recipes")


if __name__ == "__main__":
    main()
