"""Match retired protected commands from diagnostic XORCIST_EXECUTION_TRACE logs."""

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path


FIELDS = {
    "frame": r"\d+", "recording": r"\d+", "occurrence": r"\d+", "queue": r"\d+",
    "prefix": r"\d+", "checked": r"None|Some\(\d+\)",
    "kind": r'"[a-z]+"', "args": r"\[[\d, ]+\]",
    "signature": r"None|Some\(\d+\)|Some\(\[[\d, ]+\]\)",
    "argument": r"None|Some\(\d+\)", "counter": r"None|Some\(\d+\)",
    "root": r'None|Some\("[a-f0-9]+"\)', "pso": r'"[^"\r\n]*"',
    "selectors": r"[a-f0-9]{64}", "leases": r"[a-f0-9]{64}",
}
KEY = ("kind", "args", "signature", "argument", "counter", "root", "pso", "selectors")
COMMAND = ("kind", "args", "signature", "root", "pso")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ROW = re.compile(" ".join(f"{field}=(?P<{field}>{pattern})" for field, pattern in FIELDS.items()))
OPERANDS = re.compile(r"prefix=(\d+) source=\[([\d, ]+)\] executed=\[([\d, ]+)\] same=(true|false)")


PACKET = re.compile(r"member_index=(\d+) packet_size=(\d+) .*?selector_helper_submissions=(\d+) selector_helper_readbacks=(\d+)\b")


def load(path, after_world, require_indirect=False, *, packets=False, through_census=False):
    require_indirect = require_indirect or packets
    queues = defaultdict(list)
    samples = {}
    seen = set()
    damaged = 0
    frame_started = not after_world
    found_census = False
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if not frame_started:
                frame_started = "the world: the first frame of 500 draws or more" in line
                continue
            if "\x00" in line or ("[log] " in line and " lines dropped:" in line):
                if require_indirect:
                    raise ValueError(f"{path}:{number} has a discontinuity in the operand trace")
                damaged += 1
                for rows in queues.values():
                    rows.append(None)
                continue
            if through_census and "bindless work between native Presents present=" in line:
                found_census = True
                break
            if require_indirect and "protected indirect operands" in line:
                match = OPERANDS.search(ANSI.sub("", line))
                if not match:
                    raise ValueError(f"{path}:{number} has an incomplete argument sample")
                prefix, before, after, same = match.groups()
                if prefix in samples or before != after or same != "true":
                    raise ValueError(f"{path}:{number} has duplicate or altered GPU arguments for prefix {prefix}")
                samples[prefix] = tuple(map(int, before.split(",")))
                continue
            if "xorcist_gpu::execution_trace:" not in line:
                continue
            clean = ANSI.sub("", line)
            match = ROW.search(clean)
            if not match:
                raise ValueError(f"{path}:{number} has an incomplete protected execution")
            row = match.groupdict()
            if packets:
                packet = PACKET.search(clean, match.end())
                if not packet or row["checked"] == "None":
                    raise ValueError(f"{path}:{number} lacks a checked packet identity or counters")
                row["index"], row["size"], row["submits"], row["readbacks"] = map(int, packet.groups())
            if require_indirect:
                row["operands"] = ()
                if row["kind"] == '"indirect"':
                    kind, stride, count, counter, _ = map(int, row["args"][1:-1].split(","))
                    words = samples.pop(row["prefix"], ())
                    if (count != 1 or counter or row["counter"] != "None" or stride % 4
                            or len(words) != {0: 4, 1: 5, 10: 3}.get(kind) or stride < len(words) * 4
                            or any(w > 0xffffffff for w in words)):
                        raise ValueError(f"{path}:{number} lacks complete single-record GPU operands")
                    row["operands"] = words
            if row["signature"].startswith("Some(["):  # Early diagnostic build logged the union storage.
                words = json.loads(row["signature"][5:-1])
                if words[0] not in (0, 1, 10):
                    raise ValueError(f"{path}:{number} has an unknown protected indirect signature")
                row["signature"] = f"Some({words[0]})"
            identity = (row["recording"], row["occurrence"])
            if identity in seen:
                raise ValueError(f"{path}:{number} repeats a recording occurrence")
            seen.add(identity)
            row["at"] = datetime.fromisoformat(clean.split(maxsplit=1)[0])
            row["line"] = number
            queues[row["queue"]].append(row)
    if through_census and not found_census:
        raise ValueError(f"{path} has no closing bindless census")
    if samples:
        raise ValueError(f"{path} has argument samples without retired commands")
    if not queues:
        raise ValueError(f"{path} has no retired protected executions in the selected window")
    if packets:
        for rows in queues.values():
            validate_packets(path, rows)
    return queues, damaged


def validate_packets(path, rows):
    start, previous = 0, 0
    while start < len(rows):
        head = rows[start]
        size = head["size"]
        checked = int(head["checked"][5:-1])
        if size < 1 or start + size > len(rows) or checked <= max(previous, int(head["prefix"])):
            raise ValueError(f"{path}:{head['line']} incomplete packet or out-of-order submission")
        for index, row in enumerate(rows[start:start + size]):
            if (row["index"] != index or row["size"] != size or row["prefix"] != head["prefix"]
                    or row["checked"] != head["checked"]):
                raise ValueError(f"{path}:{row['line']} packet order, size or submission changed")
        start += size
        previous = checked


def packet_matches(left, right, fields):
    # A shared readback is charged once. Align whole packets so that a
    # matched suffix cannot omit the member charged for the entire lease.
    def groups(rows):
        return [rows[i:i + r["size"]] for i, r in enumerate(rows) if r["index"] == 0]

    def totals(items):
        return {"packets": len(items), "commands": sum(map(len, items)),
                "helper_submissions": sum(r["submits"] for group in items for r in group),
                "helper_readbacks": sum(r["readbacks"] for group in items for r in group)}

    def regrouped(x, y):
        # A scheduler change can turn eight singletons into one packet.
        # Align commands first, then trim each contiguous match at both
        # ends until neither trace has a partial packet. Never stitch
        # across an unmatched command to recover a shared readback.
        keys = sequence(x, fields), sequence(y, fields)
        if keys[0] == keys[1]:
            return [totals(groups(side)) for side in (x, y)]
        spans = [[], []]
        matcher = SequenceMatcher(None, *keys, autojunk=False)
        for i, j, count in matcher.get_matching_blocks():
            start = 0
            while start < count and (x[i + start]["index"] or y[j + start]["index"]):
                start += 1
            while count > start:
                a, b = x[i + count - 1], y[j + count - 1]
                if a["index"] + 1 == a["size"] and b["index"] + 1 == b["size"]:
                    break
                count -= 1
            spans[0].extend(groups(x[i + start:i + count]))
            spans[1].extend(groups(y[j + start:j + count]))
        return [totals(items) for items in spans]

    report = []
    for queue in sorted(left.keys() & right.keys()):
        a, b = groups(left[queue]), groups(right[queue])
        tokens = [[tuple(sequence(group, fields)) for group in side] for side in (a, b)]
        blocks = SequenceMatcher(None, *tokens, autojunk=False).get_matching_blocks()
        matched = [[group for block in blocks for group in side[block[i]:block[i] + block.size]]
                   for i, side in enumerate((a, b))]
        report.append({"queue": queue, "all": [totals(a), totals(b)],
                       "matched_allow_regrouping": regrouped(left[queue], right[queue]),
                       "matched": [totals(items) for items in matched],
                       "matched_multi": [totals([g for g in items if len(g) > 1]) for items in matched]})
    return report


def sequence(rows, fields):
    # Each damaged interval is a unique token. A match must end before it,
    # even when the file is compared with a second copy of itself.
    return [tuple(row[k] for k in fields) if row is not None else object() for row in rows]


def extent(rows, start, count):
    first, last = rows[start], rows[start + count - 1]
    records = rows[start:start + count]
    return {
        "span_s": (last["at"] - first["at"]).total_seconds(),
        "lines": [first["line"], last["line"]],
        "frames": [first["frame"], last["frame"]],
        "prefix_submissions": [first["prefix"], last["prefix"]],
        "unidentified_roots": sum(row["root"] == "None" for row in records),
        "unidentified_native_submissions": sum(row["checked"] == "None" for row in records),
    }


def match_queues(left, right, fields, compared=KEY):
    matches = []
    for left_queue, a in left.items():
        for right_queue, b in right.items():
            i, j, count = SequenceMatcher(None, sequence(a, fields), sequence(b, fields), autojunk=False).find_longest_match()
            if count:
                rows = list(zip(a[i:i + count], b[j:j + count]))
                changed = {field: sum(p[field] != q[field] for p, q in rows) for field in compared if field not in fields}
                matches.append({"queues": [left_queue, right_queue], "matched_commands": count,
                                "observed_commands": [sum(row is not None for row in rows) for rows in (a, b)],
                                "changed_fields": changed,
                                "left": extent(a, i, count), "right": extent(b, j, count)})
    return sorted(matches, key=lambda match: -match["matched_commands"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--after-world-marker", action="store_true", help="Ignore loading before the world marker")
    parser.add_argument("--require-indirect", action="store_true",
                        help="Require original and executed GPU operands for every protected single-record ExecuteIndirect")
    parser.add_argument("--require-packets", action="store_true",
                        help="Require GPU operands, complete ordered packets and common submission identities")
    parser.add_argument("--through-first-census", action="store_true",
                        help="Stop at the first bindless census after the selected start, including earlier retirements")
    args = parser.parse_args()
    args.require_indirect |= args.require_packets
    try:
        (left, damaged_left), (right, damaged_right) = (load(
            path, args.after_world_marker, args.require_indirect, packets=args.require_packets,
            through_census=args.through_first_census) for path in (args.left, args.right))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    fields = KEY + (("operands",) if args.require_indirect else ())
    extra = {}
    if args.require_packets:
        extra["packet_matches"] = packet_matches(left, right, fields)
        extra["packet_structure_matches_with_operands"] = packet_matches(left, right, COMMAND + ("operands",))
        fields += ("index", "size")
    exact = match_queues(left, right, fields, fields)
    complete = not (damaged_left or damaged_right) and left.keys() == right.keys() and all(
        sequence(rows, fields) == sequence(right[queue], fields) for queue, rows in left.items()
    )
    print(json.dumps({**extra, "scope": "retired protected commands by guest queue", "match_fields": fields,
                      "log_discontinuities": [damaged_left, damaged_right],
                      "all_observed_queues_match": complete,
                      "matches": exact, "command_structure_fields": COMMAND,
                      "command_structure_matches": match_queues(left, right, COMMAND, fields)}, indent=2))
    return not complete if args.require_indirect else not exact


if __name__ == "__main__":
    raise SystemExit(main())
