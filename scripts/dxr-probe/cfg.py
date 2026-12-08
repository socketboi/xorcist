"""Generate a lockstep HLSL schedule and check readbacks from a per-lane oracle."""

import argparse
import json
from pathlib import Path


# A collective's participants are lanes ready at the same logical step.
# Successor order is used by the emitter for local conditional branches.
BLOCKS = {
    "parent": ("local", ("split", "exit")),
    "split": ("local", ("left", "right")),
    "left": ("local", ("join",)),
    "right": ("local", ("child_start",)),
    "child_start": ("local", ("child_step",)),
    "child_step": ("local", ("child_effect", "join")),
    "child_effect": ("collective", ("child_step",)),
    "join": ("collective", ("parent", "exit")),
    "exit": ("terminal", ()),
}

MIX_SEED = 2166136261
MASK32 = (1 << 32) - 1
ROUNDS = 96


def graph_analysis(blocks):
    seen, order = set(), []

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        for successor in blocks[name][1]:
            visit(successor)
        order.append(name)

    visit("parent")
    terminals = {name for name, (_, edges) in blocks.items() if not edges}
    if seen != blocks.keys() or terminals != {"exit"}:
        raise ValueError("the CFG needs a reachable single exit")
    can_exit = terminals.copy()
    while True:
        extended = can_exit | {name for name, (_, edges) in blocks.items()
                               if any(target in can_exit for target in edges)}
        if extended == can_exit:
            break
        can_exit = extended
    if can_exit != seen:
        raise ValueError("a component has no path to exit")

    post = {name: seen.copy() if name not in terminals else {name} for name in order}
    while True:
        changed = False
        for name in order:
            edges = blocks[name][1]
            if not edges:
                continue
            result = {name} | set.intersection(*(post[target] for target in edges))
            changed |= result != post[name]
            post[name] = result
        if not changed:
            break
    joins = {}
    for name in blocks:
        if len(blocks[name][1]) > 1:
            strict = post[name] - {name}
            joins[name], = (node for node in strict if strict <= post[node])
    return list(reversed(order)), joins


def emit(destination):
    order, joins = graph_analysis(BLOCKS)
    lines = [f"static const uint PC_{name.upper()} = {i};" for i, name in enumerate(order)]
    lines += [f"static const uint ROUND_LIMIT = {ROUNDS};",
              "void execute_step(inout Lane lane, inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> parent,",
              "                  inout RayQuery<RAY_FLAG_SKIP_TRIANGLES> child) {",
              "    const uint ready = lane.pc;"]
    for name in order:
        kind, edges = BLOCKS[name]
        if kind == "terminal":
            continue
        if name in joins:
            lines.append(f"    // Immediate postdominator of {name}: {joins[name]}")
        lines += [f"    const bool ready_{name} = ready == PC_{name.upper()};"]
        if kind == "collective":
            lines += [f"    const uint2 mask_{name} = cohort(lane, ready_{name});",
                      f"    if (any(mask_{name})) track_cohort(lane, mask_{name}, ready_{name});"]
        else:
            lines += ["#if CFG_MODE == 1", "    GroupMemoryBarrierWithGroupSync();", "#endif"]
        args = ", ".join(f"PC_{target.upper()}" for target in edges)
        if name in {"parent", "child_start", "child_step", "join"}:
            args = "parent, child, " + args
        lines += [f"    if (ready_{name}) block_{name}(lane, {args});"]
    lines += ["}", ""]
    destination.write_text("\n".join(lines), encoding="utf-8")
    return {"order": order, "immediatePostdominators": joins,
            "exchangeBlocks": [name for name in order if BLOCKS[name][0] == "collective"],
            "stepBound": ROUNDS}


def mix(value, word):
    return ((value ^ word) * 16777619) & MASK32


def expected_group(inputs, width):
    pc = ["parent"] * 64
    parent, child_calls, child_visits = ([0] * 64 for _ in range(3))
    child_left, ledger, returns, local = ([0] * 64 for _ in range(4))
    exchanges = [MIX_SEED] * 64
    visited = [0] * 64
    for _ in range(ROUNDS):
        if all(block == "exit" for block in pc):
            break
        old = pc.copy()
        cohorts = {block: [index for index, name in enumerate(old) if name == block]
                   for block in ("join", "child_effect")}
        for index, ((limit, payload), block) in enumerate(zip(inputs, old)):
            group = cohorts.get(block)
            if group:
                eligible = [peer for peer in group if (inputs[peer][1] ^ payload) & 15 == 0]
                mask = sum(1 << peer for peer in eligible)
                for word in (mask & MASK32, mask >> 32, inputs[eligible[0]][1], inputs[eligible[-1]][1]):
                    exchanges[index] = mix(exchanges[index], word)
                visited[index] += 1
            if block == "parent":
                if parent[index] == limit:
                    pc[index] = "exit"
                else:
                    parent[index] += 1
                    pc[index] = "split"
            elif block == "split":
                pc[index] = "right" if (payload ^ parent[index]) & 1 else "left"
            elif block in ("left", "right", "child_effect"):
                delta = {"left": 3, "right": 7, "child_effect": 11}[block]
                returns[index] = mix(returns[index], ledger[index])
                ledger[index] += delta
                if block == "left":
                    local[index] += 1
                    pc[index] = "join"
                elif block == "right":
                    pc[index] = "child_start"
                else:
                    child_visits[index] += 1
                    pc[index] = "child_step"
            elif block == "child_start":
                child_left[index] = (parent[index] + payload // 16) % 3 + 1
                child_calls[index] += 1
                pc[index] = "child_step"
            elif block == "child_step":
                pc[index] = "child_effect" if child_left[index] else "join"
                child_left[index] -= bool(child_left[index])
            elif block == "join":
                pc[index] = "exit" if parent[index] >= (payload // 256) % 8 + 1 else "parent"
    if any(block != "exit" for block in pc):
        raise AssertionError("CPU schedule exhausted")
    return [
        [parent[i], child_calls[i], child_visits[i], ledger[i], 0, exchanges[i], returns[i],
         ledger[i ^ 32], visited[i], local[i], width, 0] + [0xDEADBEEF] * 52
        for i in range(64)
    ]


def verify(path, baseline):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]
    rows = [row for row in records if row.get("case") == "cfg"]
    if len(rows) != 512 or records[-1].get("status") != "PASS":
        raise ValueError(f"{path}: incomplete or failed hardware run")
    result = []
    for group in range(8):
        batch = rows[group * 64:(group + 1) * 64]
        inputs = [[int(word, 16) for word in row["input"]] for row in batch]
        expected = expected_group(inputs, batch[0]["width"])
        for lane, (row, want) in enumerate(zip(batch, expected)):
            actual = [int(word, 16) for word in row["actual"]]
            if (row["group"], row["lane"]) != (group, lane) or actual != want:
                raise ValueError(f"{path}: group {group}, lane {lane}: {actual[:12]} != {want[:12]}")
            result.append((inputs[lane], actual[:10] + actual[11:]))
    if baseline is not None and result != baseline:
        raise ValueError(f"{path}: differs from native Wave64")
    return result, [record["gpuNs"] for record in records if "gpuNs" in record]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--emit", type=Path)
    group.add_argument("--verify", nargs="+", type=Path)
    options = parser.parse_args()
    if options.emit:
        print(json.dumps(emit(options.emit), indent=2))
        return
    baseline = None
    for path in options.verify:
        baseline, times = verify(path, baseline)
        print(json.dumps({"file": path.name, "lanes": len(baseline), "gpuNs": times, "status": "PASS"}))


if __name__ == "__main__":
    main()
