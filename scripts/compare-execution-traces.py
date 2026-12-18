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


def load(path, after_world):
    queues = defaultdict(list)
    seen = set()
    damaged = 0
    frame_started = not after_world
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if not frame_started:
                frame_started = "the world: the first frame of 500 draws or more" in line
                continue
            if "\x00" in line or ("[log] " in line and " lines dropped:" in line):
                damaged += 1
                for rows in queues.values():
                    rows.append(None)
                continue
            if "xorcist_gpu::execution_trace:" not in line:
                continue
            clean = ANSI.sub("", line)
            match = ROW.search(clean)
            if not match:
                raise ValueError(f"{path}:{number} has an incomplete protected execution")
            row = match.groupdict()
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
    if not queues:
        raise ValueError(f"{path} has no retired protected executions in the selected window")
    return queues, damaged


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


def match_queues(left, right, fields):
    matches = []
    for left_queue, a in left.items():
        for right_queue, b in right.items():
            i, j, count = SequenceMatcher(None, sequence(a, fields), sequence(b, fields), autojunk=False).find_longest_match()
            if count:
                rows = list(zip(a[i:i + count], b[j:j + count]))
                changed = {field: sum(p[field] != q[field] for p, q in rows) for field in KEY if field not in fields}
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
    args = parser.parse_args()
    try:
        (left, damaged_left), (right, damaged_right) = (load(path, args.after_world_marker) for path in (args.left, args.right))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    exact = match_queues(left, right, KEY)
    print(json.dumps({"scope": "retired protected commands by guest queue", "match_fields": KEY,
                      "log_discontinuities": [damaged_left, damaged_right],
                      "matches": exact, "command_structure_fields": COMMAND,
                      "command_structure_matches": match_queues(left, right, COMMAND)}, indent=2))
    return not exact


if __name__ == "__main__":
    raise SystemExit(main())
