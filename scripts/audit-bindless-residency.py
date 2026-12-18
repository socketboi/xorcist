"""Reconcile a Present census and measure residency on actual guarded descriptor leases."""

import argparse
import collections
import csv
import datetime
import json
import pathlib
import re
import statistics
import struct


FIELD = re.compile(r'(\w+)=(Some\(\d+\)|None|"[^"]*"|\d+)')
ARRAY = re.compile(r'\b(stages|rows)=(\[[\d, \[\]]*\])')
OWNERSHIP = ("typed_null", "committed_read_only", "address_read_only",
             "writable", "other_backing")
REASON = ("sealed", "no_selector", "incomplete", "writable",
          "open_binding", "open_index", "unsealed_texture")


def present_interval(path, index):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for previous, current in zip(rows, rows[1:]):
        if int(current["present"]) == index:
            return int(previous["unix_us"]), int(current["unix_us"])
    raise ValueError(f"{path} has no preceding Present for {index}")


def log_time(line):
    return round(datetime.datetime.fromisoformat(line.split(maxsplit=1)[0]).timestamp() * 1_000_000)


def join_logs(path, index, begin):
    census = {}
    counters = None
    traces = {}
    provenance = collections.defaultdict(list)
    demand = {}
    tables = collections.defaultdict(dict)
    batch_refusals = collections.Counter()
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if not line.endswith("\n"):
                break
            if "\x00" in line or ("[log] " in line and " lines dropped:" in line):
                raise ValueError(f"{path} contains a trace discontinuity")
            if "bindless work between native Presents" in line:
                fields = dict(FIELD.findall(line))
                if int(fields["present"]) == index:
                    counters = {field: int(value) for field, value in fields.items()}
                    break
            if "closed descriptor admission census" in line:
                fields = dict(FIELD.findall(line))
                if int(fields["present"]) == index:
                    total = int(fields["total"])
                    outcomes = {reason: int(fields[reason]) for reason in REASON}
                    missing = total - sum(outcomes.values())
                    kind = fields["kind"].strip('"')
                    if missing < 0 or kind in census:
                        raise ValueError(f"invalid or repeated admission census for {kind}")
                    census[kind] = dict(total=total, outside_or_unclassified=missing, **outcomes)
            if "protected execution retired" in line and log_time(line) >= begin:
                fields = dict(FIELD.findall(line))
                prefix = int(fields["prefix"])
                if prefix in traces:
                    raise ValueError(f"duplicate execution prefix {prefix}")
                traces[prefix] = fields
            if "selector prefix cannot share guarded submission" in line and log_time(line) >= begin:
                reason = dict(FIELD.findall(line))["reason"].strip('"')
                batch_refusals[reason] += 1
            if "shader selected a leased sparse descriptor" in line:
                fields = dict(FIELD.findall(line))
                provenance[int(fields["submission"])].append(fields)
            if "retired descriptor demand" in line:
                fields = dict(FIELD.findall(line))
                prefix = int(fields["prefix"])
                if prefix in demand:
                    raise ValueError(f"duplicate descriptor demand {prefix}")
                fields["stages"] = json.loads(dict(ARRAY.findall(line))["stages"])
                demand[prefix] = fields
            if "retained descriptor rows" in line:
                fields = dict(FIELD.findall(line))
                prefix, ordinal = int(fields["prefix"]), int(fields["ordinal"])
                if ordinal in tables[prefix]:
                    raise ValueError(f"duplicate descriptor table {prefix}/{ordinal}")
                tables[prefix][ordinal] = (
                    int(fields["heap"]), int(fields["requested"]),
                    json.loads(dict(ARRAY.findall(line))["rows"]),
                    re.search(r'\bsource="?([a-z]+)"?', line).group(1) if " source=" in line else "new",
                    int(fields.get("publish_ns", 0)),
                    " observed=true " in line,
                )
    if counters is None and index is not None:
        raise ValueError(f"no diagnostic interval counters for Present {index}")
    return census, counters, traces, provenance, demand, tables, batch_refusals


def selected_reuse(traces, provenance):
    """Older provenance has no heap identity. Count descriptor payload identities only."""
    identities = set()
    counts = collections.Counter()
    observed_commands = 0
    for prefix in traces:
        rows = provenance.get(prefix, ())
        observed_commands += bool(rows)
        for row in rows:
            identity = tuple(row[field] for field in
                             ("kind", "native_format", "view_id", "view_generation", "texture"))
            counts["references"] += 1
            counts["identity_reuse"] += identity in identities
            identities.add(identity)
    return dict(observed_commands=observed_commands, distinct_payload_identities=len(identities), **counts)


def selector_cohort(stages):
    dependent = any(stage[4] > 1 for stage in stages)
    mixed = any(stage[2] for stage in stages)
    return int(dependent) | (int(mixed) << 1)


def mixed_execution(traces, demand, tables):
    reports = collections.defaultdict(collections.Counter)
    stats = ("conditional_jobs", "conditional_words", "selector_helper_submissions", "selector_helper_readbacks",
             "selector_elided_submissions", "selector_elided_readbacks")
    for prefix, trace in traces.items():
        if prefix not in demand or any(field not in trace for field in stats):
            continue
        cohort = selector_cohort(demand[prefix]["stages"])
        report = reports[("neither", "dependent_only", "mixed_only", "dependent_and_mixed")[cohort]]
        report["retired_commands"] += 1
        report["commands_with_conditional_jobs"] += int(trace["conditional_jobs"]) > 0
        report["commands_consuming_conditional_words"] += int(trace["conditional_words"]) > 0
        resident = any(
            source == "resident" for _, _, _, source, _, _ in tables.get(prefix, {}).values()
        )
        report["commands_using_resident_table"] += resident
        report["commands_using_both"] += resident and int(trace["conditional_words"]) > 0
        native_hits = int(demand[prefix].get("native_hits", 0))
        shared_fence = int(trace.get("joined_prefix", 0))
        pipelined = trace.get("pipelined_prefix", "None") != "None"
        report["published_native_view_hits"] += native_hits
        report["commands_using_published_native_views"] += native_hits > 0
        report["commands_sharing_selector_fence"] += shared_fence
        report["commands_pipelining_selector_prefix"] += pipelined
        report["commands_with_gpu_selector_or_paired_prefix"] += (
            shared_fence != 0 or pipelined or int(trace["conditional_words"]) > 0
        )
        for field in stats:
            report[field] += int(trace[field])
    return reports


def selector_workload(traces, demand, tables, provenance, path):
    """Keep the original table boundary and distinguish selections from candidates."""
    cohorts = [collections.Counter() for _ in range(4)]
    snapshots = []
    for prefix, trace in traces.items():
        stages = demand[prefix]["stages"]
        cohort = selector_cohort(stages)
        counts = cohorts[cohort]
        counts["commands"] += 1
        counts[trace["kind"].strip('"')] += 1
        counts["varying"] += any(stage[3] for stage in stages)
        counts["untracked_effects"] += any(stage[5] for stage in stages)
        rows = tables.get(prefix, {})
        counts["with_sparse_table"] += bool(rows)
        proved = set()
        observed = set()
        for selected in provenance.get(prefix, ()):
            serial = selected["texture"]
            hit = tuple(int(selected[f]) for f in
                        ("index", "kind", "native_slot", "native_format", "view_id", "view_generation"))
            observed.add(hit + (0 if serial == "None" else int(serial[5:-1]),))
        matched_at = collections.Counter()
        for heap, requested, entries, _, _, _ in rows.values():
            if not entries:
                continue
            counts["candidate_rows"] += len(entries)
            counts["omitted_rows"] += requested - len(entries)
            snapshot = []
            for entry in entries:
                index, kind, slot, fmt, tag, view, generation, backing, owner, flags = entry
                hit = (index, kind, slot, fmt, view, generation, backing)
                chosen = hit in observed
                if chosen:
                    proved.add(hit)
                    matched_at[hit] += 1
                snapshot.append((heap, index, kind, fmt, tag, view, generation, backing, owner, flags, slot, chosen))
            snapshots.append((prefix, cohort, snapshot))
        if proved != observed:
            raise ValueError(f"unmatched GPU provenance at command {prefix}")
        counts["commands_with_observed_selection"] += bool(proved)
        counts["observed_selections"] += len(proved)
        counts["ambiguous_observations"] += sum(n != 1 for n in matched_at.values())
    if path:
        with path.open("wb") as stream:
            stream.write(b"XORRSEL1")
            stream.write(struct.pack("<I", len(snapshots)))
            for prefix, cohort, rows in snapshots:
                stream.write(struct.pack("<QII", prefix, cohort, len(rows)))
                for row in rows:
                    stream.write(struct.pack("<QIIIIIIQIIII", *row))
    return dict(zip(("neither", "dependent_only", "mixed_only", "dependent_and_mixed"), cohorts))


def resident_replay(traces, demand, tables, provenance, path):
    # A row's logical key includes the actual heap and the shader view kind.
    # Native slot numbers are deliberately excluded from its identity. The
    # experiment models fresh persistent slots, not the capture's transient leases.
    versions = set()
    current = {}
    native_slots = collections.defaultdict(set)
    ownership = collections.Counter()
    counts = collections.Counter()
    boundaries = collections.Counter()
    table_cache = collections.OrderedDict()
    physical_cache = collections.OrderedDict()
    physical_rows = 0
    table_uses = set()
    timings = collections.defaultdict(lambda: collections.defaultdict(list))
    replay = []
    for prefix in traces:
        if prefix not in demand:
            continue
        record = demand[prefix]
        stage_plans = record["stages"]
        rows = tables.get(prefix, {})
        if sorted(rows) != list(range(int(record["table_count"]))):
            raise ValueError(f"incomplete recorded tables of command {prefix}")
        counts["recorded_commands"] += 1
        if not rows:
            boundaries["no_sparse_table"] += 1
            continue
        counts["commands_with_sparse_tables"] += 1
        flags = set()
        if not stage_plans or any(stage[0] for stage in stage_plans):
            flags.add("missing_heap_plan")
        if any(stage[2] for stage in stage_plans):
            flags.add("other_dynamic_views")
        if any(stage[5] for stage in stage_plans):
            flags.add("writes_or_address_reads")
        if any(stage[3] for stage in stage_plans):
            counts["commands_with_varying_selectors"] += 1
        if any(stage[4] > 1 for stage in stage_plans):
            counts["commands_with_dependent_selectors"] += 1
        if any(requested != len(entries) for _, requested, entries, _, _, _ in rows.values()):
            flags.add("omitted_rows_require_ordered_guard")
        seen = {}
        exact = set()
        for ordinal, (heap, requested, entries, source, publish_ns, observed) in rows.items():
            counts["table_snapshots"] += 1
            counts[f"table_source_{source}"] += 1
            counts["table_row_requests"] += requested
            snapshot_bytes = (len(entries) + 2) * 16
            counts["snapshot_bytes"] += snapshot_bytes
            counts[f"table_bytes_{source}"] += snapshot_bytes
            table_rows = {}
            for entry in entries:
                index, kind, slot, fmt, tag, view, generation, backing, owner, resource_flags = entry
                if owner >= len(OWNERSHIP):
                    raise ValueError(f"unknown ownership class at command {prefix}")
                key = (heap, index, kind)
                payload = (fmt, tag, view, generation, backing, owner, resource_flags)
                version = (key, payload)
                ownership[OWNERSHIP[owner]] += 1
                counts["row_references"] += 1
                counts["resident_row_reuse"] += version in versions
                versions.add(version)
                counts["logical_key_rewrites"] += key in current and current[key] != payload
                current[key] = payload
                native_slots[version].add(slot)
                exact.add((index, kind, slot, fmt, view, generation, backing))
                if owner != 1:
                    flags.add("other_ownership_class")
                if key in seen and seen[key] != payload:
                    flags.add("stage_specific_versions")
                seen[key] = payload
                if key in table_rows:
                    raise ValueError(f"duplicate logical slot in table {prefix}/{ordinal}")
                table_rows[key] = payload
            if table_rows:
                # Stage versions stay distinct even if a command binds two
                # incarnations of the same logical key.
                replay.append((prefix, ordinal, table_rows))
                # The retained native slots would keep the same physical
                # indices for these exact payloads. Captured transient slot
                # numbers are not part of this table-version identity.
                identity = (heap, tuple(sorted(table_rows.items())))
                counts["identical_table_repeats"] += identity in table_uses
                table_uses.add(identity)
                if identity in table_cache:
                    table_cache.move_to_end(identity)
                    counts["table_repeats_with_128_entries"] += 1
                    counts["table_upload_bytes_avoided_at_128"] += (len(entries) + 2) * 16
                else:
                    table_cache[identity] = None
                    if len(table_cache) > 128:
                        table_cache.popitem(last=False)
                physical = (heap, tuple(sorted((entry[0], entry[1], entry[2]) for entry in entries)))
                if publish_ns and not observed and source in ("new", "resident"):
                    timings[(identity, physical)][source].append(publish_ns)
                if physical in physical_cache:
                    physical_cache.move_to_end(physical)
                    counts["physical_signatures_reused_at_128"] += 1
                    counts["physical_signature_upload_bytes_avoided_at_128"] += (len(entries) + 2) * 16
                elif len(entries) <= 8192:
                    while len(physical_cache) >= 128 or physical_rows + len(entries) > 8192:
                        _, removed = physical_cache.popitem(last=False)
                        physical_rows -= removed
                    physical_cache[physical] = len(entries)
                    physical_rows += len(entries)
        for selected in provenance.get(prefix, ()):
            serial = selected["texture"]
            hit = tuple(int(selected[f]) for f in
                        ("index", "kind", "native_slot", "native_format", "view_id", "view_generation"))
            hit += (0 if serial == "None" else int(serial[5:-1]),)
            if hit not in exact:
                raise ValueError(f"GPU-selected row is absent from the captured leases of {prefix}")
            counts["gpu_selected_rows_confirmed"] += 1
        boundaries.update(flags)
        if seen and not flags:
            counts["commands_with_committed_sparse_footprint"] += 1
    counts["versioned_rows"] = len(versions)
    counts["logical_rows"] = len(current)
    counts["versions_seen_in_multiple_native_slots"] = sum(len(slots) > 1 for slots in native_slots.values())
    if path:
        if not replay:
            raise ValueError("the interval contains no complete resident metadata replay input")
        write_replay(path, replay)
    pairs = [group for group in timings.values() if "new" in group and "resident" in group]
    publication = {
        "matched_exact_tables": len(pairs),
        "new_observations": sum(len(group["new"]) for group in pairs),
        "resident_observations": sum(len(group["resident"]) for group in pairs),
    }
    if pairs:
        for source in ("new", "resident"):
            publication[f"median_per_table_{source}_us"] = statistics.median(
                statistics.median(group[source]) for group in pairs
            ) / 1000
    return {"counts": counts, "ownership": ownership, "overlapping_boundaries": boundaries,
            "matched_cpu_table_publication": publication}


def write_replay(path, replay):
    """Ordered real table versions and lookup requests for the metadata replay."""
    with path.open("wb") as stream:
        stream.write(b"XORRSID1")
        stream.write(struct.pack("<I", len(replay)))
        for prefix, ordinal, rows in replay:
            stream.write(struct.pack("<QII", prefix, ordinal, len(rows)))
            for (heap, index, kind), (fmt, tag, view, generation, backing, owner, flags) in rows.items():
                stream.write(struct.pack("<QIIIIIIQII", heap, index, kind, fmt, tag,
                                         view, generation, backing, owner, flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=pathlib.Path)
    window = parser.add_mutually_exclusive_group(required=True)
    window.add_argument("--present", type=int)
    window.add_argument("--partial", action="store_true", help="Use complete observed retirements in a bounded capture")
    parser.add_argument("--metadata-replay", type=pathlib.Path)
    parser.add_argument("--selector-replay", type=pathlib.Path,
                        help="Write command-scoped resident input including actual GPU observations")
    parser.add_argument("--selector-range", nargs=2, type=int, metavar=("FIRST_PREFIX", "LAST_PREFIX"),
                        help="Restrict selector replay input to consecutive protected retirements in one queue")
    args = parser.parse_args()
    if args.selector_range and not args.selector_replay:
        parser.error("--selector-range requires --selector-replay")
    if args.partial:
        begin, end = 0, None
    else:
        begin, end = present_interval(args.run / "present.csv", args.present)
    documents = join_logs(args.run / "stderr.log", args.present, begin)
    census, counters, traces, provenance, demand, tables, batch_refusals = documents
    report = {
        "present": args.present,
        "interval_ms": None if end is None else (end - begin) / 1000,
        "admission": census,
        "total": {key: sum(row[key] for row in census.values())
                  for key in ("total", *REASON, "outside_or_unclassified")},
        "counters": counters,
        "retired_protected_commands": len(traces),
        "selector_batch_refusals": batch_refusals,
        "selected_provenance": selected_reuse(traces, provenance),
        "resident_replay": resident_replay(traces, demand, tables, provenance, args.metadata_replay),
        "mixed_execution": mixed_execution(traces, demand, tables),
    }
    if args.selector_replay:
        selected = traces
        if args.selector_range:
            first, last = args.selector_range
            prefixes = list(traces)
            if first not in traces or last not in traces or prefixes.index(first) > prefixes.index(last):
                parser.error("selector range endpoints must occur in order within this capture")
            span = prefixes[prefixes.index(first):prefixes.index(last) + 1]
            selected = {prefix: traces[prefix] for prefix in span}
            if len({entry["queue"] for entry in selected.values()}) != 1 or any(
                prefix not in demand or not any(table[2] for table in tables.get(prefix, {}).values()) for prefix in span
            ):
                parser.error("selector range crosses a queue or lacks captured selector tables")
            report["selector_range"] = dict(first=first, last=last, commands=len(span),
                                            pipelines=len({entry["pso"] for entry in selected.values()}))
        report["selector_workload"] = selector_workload(selected, demand, tables, provenance, args.selector_replay)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
