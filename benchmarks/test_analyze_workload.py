import json
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from analyze_workload import graph, nsight, pairs, resource_graph


class WorkloadTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def file(self, name, contents):
        path = self.root / name
        path.write_text(contents, encoding="utf-8")
        return path

    def test_graph_uses_matched_fence_and_accounts_each_interval_once(self):
        def event(phase, thread, time, name, **extra):
            return dict(pid=1, ph=phase, tid=thread, ts=time, name=name, **extra)

        source = self.file("trace.json", json.dumps({"traceEvents": [
            event("i", 1, 0, "a frame ends"),
            event("X", 2, 0, "prepare", dur=80),
            event("X", 2, 80, "ExecuteCommandLists", dur=30, cat="Sent", args={"a": 7, "b": 1}),
            event("X", 0, 130, "submission 7", dur=220),
            event("X", 1, 100, "wait", dur=300, cat="wait", args={"fence": "7"}),
            event("i", 1, 450, "a frame ends"),
        ]}))
        parsed = graph(source)
        frame = parsed["frames"][0]
        self.assertEqual(frame["accounted_ms"], frame["duration_ms"])
        self.assertEqual(frame["by_cause_ms"]["gpu_submission"], 0.22)
        self.assertEqual({edge["kind"] for edge in parsed["dependency_edges"]},
                         {"cpu_submit_to_gpu", "gpu_signal_to_wait"})

    def test_resource_graph_keeps_recorded_order_and_base_slot_provenance(self):
        source = self.file("workload.tsv", "victory-workload\t1\n"
                           "delta\t0\t5\t0\t8\t0\n"
                           "view\t0\t11\t3\t2\t5\n"
                           "list\t0\t0\t0\t2\n"
                           "table\t0\t0\t11\t3\n"
                           "access\t0\t0\tread\t5\n"
                           "list\t1\t0\t0\t1\n"
                           "access\t1\t0\twrite\t5\n")
        parsed = resource_graph(source)
        self.assertIn(("5", 0, -1, 0, 0, "RAW"), parsed["potential_hazards"])
        self.assertIn(("5", 0, 0, 1, 0, "WAR"), parsed["potential_hazards"])
        self.assertEqual(parsed["recorded_lists"][0]["descriptor_tables"][0]["base_write"]["resource"], 5)

    def test_screening_requires_enough_pairs_and_exceeding_control_noise(self):
        def sample(mode, b):
            return self.file(mode, "victory-component\t1\n"
                             f"mode\t{mode}\ncount\tqueries\t1\n"
                             + "".join(f"pair\tlookup\t{i}\t100\t{b}\n" for i in range(20)))

        trial, control = sample("AB", 95), sample("AA", 90)
        self.assertEqual(pairs(trial, 20)["components"]["lookup"]["screening"], "noise_unmeasured")
        self.assertEqual(pairs(trial, 21, control)["components"]["lookup"]["screening"], "insufficient")
        self.assertEqual(pairs(trial, 20, control)["components"]["lookup"]["screening"], "inconclusive")
        sample("AB", 70)
        self.assertEqual(pairs(trial, 20, control)["components"]["lookup"]["screening"], "positive")

    def test_nsight_filters_pid_and_unions_overlapping_queue_intervals(self):
        path = self.root / "dx12.sqlite"
        manifest = self.file("result.json", '{"pid": 7, "input_epoch_unix_us": 1000000}')
        tid = (7 << 24) | 9
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE TARGET_INFO_SESSION_START_TIME (utcEpochNs);
                CREATE TABLE DX12_WORKLOAD (gpu,longContextId,commandListType,start,end,globalTid);
                CREATE TABLE DX12_API (nameId,start,end,globalTid);
                CREATE TABLE StringIds (id, value);
                CREATE TABLE ProcessStreams (globalPid, filenameId, contentId);
                INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES (1000000000);
                INSERT INTO StringIds VALUES (1,'ExecuteCommandLists'),(2,'stdout_fixture.log'),
                    (3,'frame generation off');
            """)
            ms = 1_000_000
            db.executemany("INSERT INTO DX12_WORKLOAD VALUES (0, 4, 0, ?, ?, ?)", [
                (42_999 * ms, 43_002 * ms, tid),
                (43_001 * ms, 43_004 * ms, tid),
                (72_000 * ms, 72_002 * ms, tid),
                (43_000 * ms, 72_000 * ms, (8 << 24) | 9),
            ])
            db.execute("INSERT INTO ProcessStreams VALUES (?, 2, 3)", (7 << 24,))
            db.commit()
        result = nsight(path, manifest, self.root)
        self.assertEqual(result["queues"][0]["batches"], 2)
        self.assertEqual(result["queues"][0]["busy_union_ms"], 4)
        self.assertTrue(result["runtime_fg_off"])


if __name__ == "__main__":
    unittest.main()
