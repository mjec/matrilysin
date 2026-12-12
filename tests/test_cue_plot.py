"""Tests for cue_plot's bucketing, ticks and SVG building.

Run from the repository root:
    uv run --with numpy --with scipy python -m unittest discover -s scripts/cue-trial/tests -v
"""
import os
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cue_plot as p  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"


class BucketMaxTest(unittest.TestCase):
    def test_takes_the_max_of_each_bucket(self):
        out = p.bucket_max(np.array([0.1, 0.9, 0.2, 0.3, 0.4, 0.2]), 3)
        self.assertEqual(out.tolist(), [0.9, 0.4])

    def test_a_short_last_bucket_still_counts(self):
        out = p.bucket_max(np.array([0.1, 0.2, 0.3, 0.8]), 3)
        self.assertEqual(out.tolist(), [0.3, 0.8])

    def test_one_narrow_peak_survives(self):
        scores = np.zeros(1000)
        scores[517] = 1.0
        out = p.bucket_max(scores, 100)
        self.assertEqual(out.max(), 1.0)
        self.assertEqual(int(np.argmax(out)), 5)

    def test_empty_gives_empty(self):
        self.assertEqual(p.bucket_max(np.array([]), 5).size, 0)


class PeaksAboveTest(unittest.TestCase):
    def test_reports_seconds_and_score_of_each_peak_above_thresh(self):
        score = np.zeros(100)
        score[20], score[70], score[40] = 0.95, 0.85, 0.5
        self.assertEqual(p.peaks_above(score, 10, 0.8, 10), [(2.0, 0.95), (7.0, 0.85)])

    def test_a_peaks_shoulders_are_not_separate_peaks(self):
        score = np.zeros(100)
        score[20:23] = [0.9, 0.95, 0.9]
        self.assertEqual(p.peaks_above(score, 10, 0.8, 10), [(2.1, 0.95)])


class TicksTest(unittest.TestCase):
    def test_every_five_minutes_for_a_long_episode(self):
        self.assertEqual(p.ticks(3000), [0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000])

    def test_step_grows_so_there_are_not_too_many(self):
        self.assertLessEqual(len(p.ticks(4 * 3600)), 25)

    def test_short_audio_gets_a_finer_step(self):
        self.assertEqual(p.ticks(100)[:3], [0, 5, 10])


class BuildSvgTest(unittest.TestCase):
    def build(self, **kw):
        series = [p.Series("begin.wav", [0.0, 0.5, 1.0], [(2.0, 1.0)]),
                  p.Series("end.wav first ¼", [0.2, 0.1, 0.3], [])]
        return p.build_svg(series, bucket_s=1.0, thresh=0.8, **kw)

    def test_is_well_formed_svg_with_a_polyline_per_series(self):
        root = ET.fromstring(self.build())
        self.assertEqual(root.tag, SVG + "svg")
        self.assertEqual(len(root.findall(f".//{SVG}polyline")), 2)

    def test_polylines_are_in_distinct_colours(self):
        root = ET.fromstring(self.build())
        colours = {e.get("stroke") for e in root.findall(f".//{SVG}polyline")}
        self.assertEqual(len(colours), 2)

    def test_legend_and_threshold_and_peak_labels_are_present(self):
        text = " ".join(t.text or "" for t in ET.fromstring(self.build()).iter(SVG + "text"))
        self.assertIn("begin.wav", text)
        self.assertIn("end.wav first ¼", text)
        self.assertIn("0:02 1.00", text)
        self.assertIn("0.8", text)

    def test_labels_are_escaped(self):
        series = [p.Series("a&b<c>.wav", [0.0, 1.0], [])]
        root = ET.fromstring(p.build_svg(series, bucket_s=1.0, thresh=0.8))
        self.assertIn("a&b<c>.wav", [t.text for t in root.iter(SVG + "text")])

    def test_has_a_dashed_threshold_line(self):
        root = ET.fromstring(self.build())
        self.assertTrue([e for e in root.iter(SVG + "line") if e.get("stroke-dasharray")])


if __name__ == "__main__":
    unittest.main()
