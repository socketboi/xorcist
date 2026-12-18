"""Join local Gen9 recipes to recorded graphics commands without replaying a title."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re


STAGE = {"0": "vertex", "5": "compute", "7": "mesh"}
COMMAND = re.compile(rb"^\d+ list 0x[0-9a-f]+ (?:dispatch|draw\w*|indexed|mesh|indirect) ")
SHADER = re.compile(rb"\b(vertex|compute|mesh) ([0-9a-f]{16})\b")


def load_groups(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.startswith("group\t"):
                _, shader, stage, block, roots, rows, exports, recipes = line.rstrip("\r\n").split("\t")
                groups[STAGE[stage], shader].append((int(block), roots, int(rows), int(exports), recipes))
    return groups


def command_counts(paths, groups):
    counts, frame_counts, kinds = Counter(), Counter(), Counter()
    for path in paths:
        in_frame = set()
        with path.open("rb") as stream:
            for line in stream:
                match = COMMAND.match(line)
                if match is None:
                    continue
                # Only the pipeline label attached to this command. Ignore descriptor
                # details and any command labels repeated by the state dump.
                start = line.find(b" [", match.end() - 1)
                end = line.find(b"]", start)
                if start < 0 or end < 0:
                    continue
                labels = set(SHADER.findall(line[start:end]))
                for stage, shader in labels:
                    key = stage.decode(), shader.decode()
                    if key in groups:
                        counts[key] += 1
                        in_frame.add(key)
                        kinds[key, match.group().split()[3].decode()] += 1
        frame_counts.update(in_frame)
    return counts, frame_counts, kinds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", type=Path)
    parser.add_argument("profiles", type=Path, help="directory containing saved runs")
    parser.add_argument("--run-glob", default="story000-targeted-classified-*")
    args = parser.parse_args()
    groups = load_groups(args.groups)
    paths = sorted(args.profiles.glob(f"{args.run_glob}/frames/*-ops.txt"))
    if not groups or not paths:
        parser.error("a group dump and at least one saved frame log are required")
    counts, frames, kinds = command_counts(paths, groups)
    print(f"# {len(paths)} files from {len({x.parent.parent for x in paths})} runs, "
          f"{len(counts)} matching shaders, {sum(len(groups[k]) for k in counts)} matching groups")
    print("stage\tshader\tcommands\tfiles\tkinds\tblock\troots\trows\texports\trecipes")
    for key in sorted(counts, key=lambda x: (-counts[x], x)):
        by_kind = ",".join(f"{kind}={count}" for (shader, kind), count in kinds.items() if shader == key)
        for group in groups[key]:
            print(*key, counts[key], frames[key], by_kind, *group, sep="\t")


if __name__ == "__main__":
    main()
