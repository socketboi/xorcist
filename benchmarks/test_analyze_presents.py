"""Synthetic captures for the offline present analyzer."""

import csv
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyze_presents import analyze, frame_stats, timestamp_us


HOST_FIELDS = ("unix_us", "frame_ms", "present_status", "rows_lost", "draws", "pipe_made", "pipe_loaded")
DISPLAY_FIELDS = ("ProcessID", "SwapChainAddress", "TimeInDateTime", "MsUntilDisplayed", "MsBetweenDisplayChange",
                  "FrameType", "PresentMode", "MsGPUBusy")


class AnalyzePresentsTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.world = timestamp_us("2026-1-2 6:00:00.000000000", 360)
        (self.directory / "result.json").write_text(json.dumps({"world_unix_us": self.world}), encoding="utf-8")
        (self.directory / "arguments.txt").write_text(
            "--no-framegen-ready\nVICTORY_FRAMEGEN=0\nVICTORY_FRAMEGEN_X=0\nVICTORY_FSR_FRAMEGEN=0\n", encoding="utf-8")
        (self.directory / "stdout.log").write_text("upscaling DLSS on, frame generation off\n", encoding="utf-8")
        (self.directory / "stderr.log").write_text("Streamline loaded framegen=false mfg_loaded=false\n", encoding="utf-8")
        self.host = [
            (self.world + 900_000, 10, 0, 0, 2, 0, 0),
            (self.world + 1_100_000, 20, 0, 0, 3, 0, 1),
            (self.world + 1_400_000, 30, 2, 0, 5, 0, 0),
            (self.world + 1_900_000, 40, 1, 0, 7, 1, 1),
            (self.world + 2_000_000, 80, 0, 0, 11, 0, 0),
        ]
        self.display = [
            (10, "0x1", "2026-1-2 6:00:00.900000000", 0, 10, "Application", "Flip", "NA"),
            (10, "0x1", "2026-1-2 6:00:00.990000000", 30, 20, "Application", "Flip", 10),
            (10, "0x1", "2026-1-2 6:00:01.900000000", 0, 40, "Application", "Flip", "NA"),
            (10, "0x1", "2026-1-2 6:00:02.000000000", 0, 80, "Application", "Flip", "NA"),
        ]

    def run_analysis(self, **options):
        for name, fields, rows in (("present.csv", HOST_FIELDS, self.host), ("display.csv", DISPLAY_FIELDS, self.display)):
            with (self.directory / name).open("w", encoding="utf-8", newline="") as destination:
                writer = csv.writer(destination)
                writer.writerow(fields)
                writer.writerows(rows)
        return analyze(self.directory, Decimal(1), Decimal(2), options.pop("offset_minutes", 360), **options)

    def test_window_counts_display_at_shown_time_and_rejects_bad_host_status(self):
        result = self.run_analysis()
        engine = result["engine"]
        display = result["display"]
        self.assertEqual(engine["frames"]["count"], 2)
        self.assertEqual(engine["other_statuses"], {"2": 1})
        self.assertEqual(engine["metrics"]["draws"]["mean"], 5)
        self.assertIsNone(engine["metrics"]["copies_mb"])
        self.assertAlmostEqual(engine["pipeline_and_shader_totals"]["library_reuse_proxy"], 2 / 3)
        self.assertEqual(display["frames"]["count"], 2)
        self.assertEqual(display["frames"]["p95_ms"], 40)
        self.assertEqual(display["frames"]["low_0_1_percent_fps"], 25)
        self.assertEqual(display["metrics"]["MsGPUBusy"]["samples"], 1)
        self.assertEqual(display["whole_second_frame_counts"], [2])
        slow, unmatched = display["slowest_shown"]
        self.assertEqual(slow["interval_ms"], 40)
        self.assertEqual(slow["nearby_engine_row"]["metrics"]["draws"], 7)
        self.assertIsNone(unmatched["nearby_engine_row"])

    def test_fixed_window_excludes_boundary_spanning_interval_from_tail(self):
        old = self.display[1]
        self.display[1] = (*old[:4], 13_105, *old[5:])
        display = self.run_analysis()["display"]
        window = display["window"]
        self.assertEqual(window["fps"], 2)
        self.assertEqual(window["shown_frames"], 2)
        self.assertEqual(window["duration_ms"], 1000)
        self.assertEqual(window["leading_gap_ms"], 20)
        self.assertEqual(window["trailing_gap_ms"], 100)
        self.assertEqual(window["intervals_started_before_window"], 1)
        self.assertEqual(window["fully_contained_intervals"]["p99_ms"], 40)
        self.assertEqual(display["frames"]["worst_ms"], 13_105)

    def test_omission_check_rejects_rt_off_and_unobserved_or_dropped_draws(self):
        with self.assertRaisesRegex(ValueError, "VICTORY_HW_RT=1"):
            self.run_analysis(reject_pipeline_omissions=True)
        with (self.directory / "arguments.txt").open("a", encoding="utf-8") as arguments:
            arguments.write("VICTORY_HW_RT=1\n")
        with self.assertRaisesRegex(ValueError, "complete dropped-draw/dispatch counter"):
            self.run_analysis(reject_pipeline_omissions=True)
        for dropped in (0, 1):
            with (self.directory / "present.csv").open("w", encoding="utf-8", newline="") as destination:
                writer = csv.writer(destination)
                writer.writerow((*HOST_FIELDS, "dropped"))
                writer.writerows((*row, dropped if i == 1 else 0) for i, row in enumerate(self.host))
            if dropped:
                with self.assertRaisesRegex(ValueError, "recorded dropped draws or dispatches"):
                    analyze(self.directory, Decimal(1), Decimal(2), 360, reject_pipeline_omissions=True)
            else:
                report = analyze(self.directory, Decimal(1), Decimal(2), 360, reject_pipeline_omissions=True)
                self.assertEqual(report["engine"]["metrics"]["dropped"]["max"], 0)

    def test_slow_present_does_not_guess_between_two_nearby_engine_rows(self):
        self.host.append((self.world + 1_901_000, 10, 0, 0, 8, 0, 0))
        slowest = self.run_analysis()["display"]["slowest_shown"][0]
        self.assertEqual(slowest["interval_ms"], 40)
        self.assertIsNone(slowest["nearby_engine_row"])

    def test_slowest_percent_uses_the_mean_of_the_tail(self):
        report = frame_stats([10] * 100 + [50, 100], 30)
        self.assertEqual(report["low_1_percent_samples"], 2)
        self.assertEqual(report["p99_ms"], 50)
        self.assertAlmostEqual(report["low_1_percent_fps"], 1000 / 75)

    def test_generated_and_unknown_frame_types_are_rejected_on_secondary_swap_chain(self):
        for frame_type in ("NVIDIA DLSS-FG", "Not Set", ""):
            with self.subTest(frame_type=frame_type):
                self.display.append((10, "0x2", "2026-1-2 6:00:01.100000000", 0, 0, frame_type, "Flip", 1))
                with self.assertRaisesRegex(ValueError, "non-Application FrameType"):
                    self.run_analysis(swap_chain="0x1")
                self.display.pop()

    def test_ambiguous_swap_chain_requires_explicit_selection(self):
        self.display += [(row[0], "0x2", *row[2:]) for row in self.display]
        with self.assertRaisesRegex(ValueError, "ambiguous dominant swap chain"):
            self.run_analysis()
        self.assertEqual(self.run_analysis(swap_chain="0x2")["display"]["swap_chain"], "0x2")

    def test_incomplete_capture_and_wrong_offset_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "UTC offset"):
            self.run_analysis(offset_minutes=0)
        self.display.pop()
        with self.assertRaisesRegex(ValueError, "does not cover"):
            self.run_analysis()

    def test_engine_loss_counter_rejects_a_biased_capture(self):
        self.host[1] = (self.world + 1_100_000, 20, 0, 1, 3, 0, 1)
        with self.assertRaisesRegex(ValueError, "engine benchmark dropped rows"):
            self.run_analysis()

    def test_runtime_and_conflicting_launch_switches_are_rejected(self):
        (self.directory / "stderr.log").write_text("framegen=true\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "runtime log reports frame generation enabled"):
            self.run_analysis()
        with (self.directory / "arguments.txt").open("a", encoding="utf-8") as arguments:
            arguments.write("victory_framegen=1\n")
        with self.assertRaisesRegex(ValueError, "explicitly disable VICTORY_FRAMEGEN"):
            self.run_analysis()


if __name__ == "__main__":
    unittest.main()
