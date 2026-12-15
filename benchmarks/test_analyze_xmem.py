"""Synthetic XMem timelines and periodic stream counters."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyze_xmem import analyze_stream_log, analyze_timeline, STREAM_FIELDS


MAP = "the title's XMemMapPhysicalPages"
COPY = "the title's CopyPageMappings"
ACQUIRE = "XMemMapPhysicalPages: acquiring mapping locks"
REPLACE = "XMemMapPhysicalPages: replacing views"
WRITER = "title memory: waiting for another remap"


def span(name, at, duration, tid=1, **fields):
    return {"pid": 1, "tid": tid, "ph": "X", "cat": "Span", "name": name, "ts": at, "dur": duration, **fields}


def point(at):
    return {"pid": 1, "tid": 1, "ph": "i", "name": "a frame ends", "ts": at}


def wait(at, duration, tid=1, address="watch::title_memory_remapping_of"):
    return {"pid": 1, "tid": tid, "ph": "X", "name": "wait", "ts": at, "dur": duration, "cat": "wait",
            "args": {"what": "WaitOnAddress", "at": address}}


class AnalyzeXMemTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "trace.json"
        self.events = [point(0), point(1000), point(3000), point(5000)]

    def run_analysis(self, **options):
        self.file.write_text(json.dumps({"traceEvents": self.events}), encoding="utf-8")
        return analyze_timeline(self.file, **options)

    def test_nested_sections_are_attributed_once_to_innermost_call(self):
        self.events += [span(MAP, 1000, 3100), span(ACQUIRE, 1000, 1000), span(WRITER, 1100, 600),
                        wait(1600, 250), span(COPY, 1700, 400), wait(1900, 100), span(REPLACE, 2000, 1650),
                        span(MAP, 2000, 1000, tid=2), span(REPLACE, 2200, 300, tid=3),
                        wait(1100, 200, address="unrelated::lock")]
        report = self.run_analysis()
        calls = report["operations"]["xmem_map_physical_pages"]
        self.assertEqual(calls["complete_call_count_observed"], 2)
        self.assertAlmostEqual(calls["complete_call_elapsed"]["sum_observed_ms"], 4.1)
        self.assertAlmostEqual(calls["complete_call_wall_union_ms"], 3.1)
        sections = calls["nested_section_duration_by_call"]
        self.assertAlmostEqual(sections["any_observed_section"]["sum_observed_ms"], 2.65)
        self.assertEqual(sections["acquire_mapping_locks"]["observations"], 1)
        self.assertEqual(sections["mapping_os_wait"]["sum_observed_ms"], 0.25)
        self.assertIsNone(sections["global_mapping_lock"])
        self.assertEqual(report["unattributed_nested_events"], {"replace_views": 1})
        copied = report["operations"]["copy_page_mappings"]
        self.assertEqual(copied["longest_observed_calls"][0]["observed_sections_ms"], {"mapping_os_wait": 0.1})

    def test_boundary_spans_are_excluded_and_missing_sections_remain_null(self):
        self.events += [span(MAP, 1000, 3100), span(MAP, 2000, 500), span(MAP, 4000, 500), span(MAP, 3900, 200)]
        report = self.run_analysis(start=1250, end=4000)
        maps = report["operations"]["xmem_map_physical_pages"]
        self.assertEqual(maps["complete_call_count_observed"], 1)
        self.assertEqual(maps["boundary_call_count_excluded"], 2)
        self.assertEqual(maps["complete_call_elapsed"]["p95_observed_ms"], 0.5)
        self.assertIsNone(maps["nested_section_duration_by_call"]["any_observed_section"])
        self.assertEqual(report["frame_end_markers_observed"], 1)
        self.assertEqual(report["coverage"], "diagnostic samples only")
        self.assertIsNone(report["lost_events_reported_by_companion_summary"])

    def test_exporter_rounding_is_clipped_to_parent_bounds(self):
        self.events += [span(MAP, 100, 400), span(ACQUIRE, 99.9, 400.2)]
        sections = self.run_analysis()["operations"]["xmem_map_physical_pages"]["nested_section_duration_by_call"]
        self.assertEqual(sections["acquire_mapping_locks"]["max_observed_ms"], 0.4)

    def test_loss_is_reported_from_companion_and_bad_windows_fail(self):
        self.file.with_suffix(".txt").write_text("3 frames in 16.0 ms\n42 events were lost: the buffer was full\n", encoding="utf-8")
        self.assertEqual(self.run_analysis()["lost_events_reported_by_companion_summary"], 42)
        with self.assertRaisesRegex(ValueError, "provide both"):
            self.run_analysis(start=3000)
        with self.assertRaisesRegex(ValueError, "timestamp envelope"):
            self.run_analysis(start=3000, end=6000)

    def test_stream_rows_have_separate_units_and_maxima(self):
        rows = ["R\tignored"]
        for at, value in ((1000, 5), (2000, 8), (3000, 100)):
            rows.append("\t".join(map(str, ("M", at, *([value] * len(STREAM_FIELDS)), 2, 4))))
        self.file.write_text("\n".join(rows), encoding="utf-8")
        report = analyze_stream_log(self.file, 1000, 3000)
        self.assertEqual(report["selected_record_count"], 2)
        self.assertEqual(report["aggregate"]["title_mapping_calls"], 13)
        self.assertEqual(report["aggregate"]["title_mapping_max_ms"], 8)
        self.assertIsNone(analyze_stream_log(self.file, 0, 1000)["aggregate"]["title_mapping_calls"])

    def test_incomplete_stream_counter_is_rejected(self):
        self.file.write_text("M\t1000\t5\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "incomplete stream M record"):
            analyze_stream_log(self.file, 1000, 3000)


if __name__ == "__main__":
    unittest.main()
