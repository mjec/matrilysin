"""Tests for plot's bucketing, ticks, SVG and HTML building.

The page's own logic is tested in plot.test.js (see test_plot_js.py).

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import base64
import json
import re
import unittest
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from matrilysin import plot as p

SVG = "{http://www.w3.org/2000/svg}"


class BucketMaxTest(unittest.TestCase):
    def test_takes_the_max_of_each_bucket(self) -> None:
        out = p.bucket_max(np.array([0.1, 0.9, 0.2, 0.3, 0.4, 0.2]), 3)
        self.assertEqual(out.tolist(), [0.9, 0.4])

    def test_a_short_last_bucket_still_counts(self) -> None:
        out = p.bucket_max(np.array([0.1, 0.2, 0.3, 0.8]), 3)
        self.assertEqual(out.tolist(), [0.3, 0.8])

    def test_one_narrow_peak_survives(self) -> None:
        scores = np.zeros(1000)
        scores[517] = 1.0
        out = p.bucket_max(scores, 100)
        self.assertEqual(out.max(), 1.0)
        self.assertEqual(int(np.argmax(out)), 5)

    def test_empty_gives_empty(self) -> None:
        self.assertEqual(p.bucket_max(np.array([]), 5).size, 0)


class PeaksAboveTest(unittest.TestCase):
    def test_reports_seconds_and_score_of_each_peak_above_thresh(self) -> None:
        score = np.zeros(100)
        score[20], score[70], score[40] = 0.95, 0.85, 0.5
        self.assertEqual(p.peaks_above(score, 10, 0.8, 10), [(2.0, 0.95), (7.0, 0.85)])

    def test_a_peaks_shoulders_are_not_separate_peaks(self) -> None:
        score = np.zeros(100)
        score[20:23] = [0.9, 0.95, 0.9]
        self.assertEqual(p.peaks_above(score, 10, 0.8, 10), [(2.1, 0.95)])


class TicksTest(unittest.TestCase):
    def test_every_five_minutes_for_a_long_episode(self) -> None:
        self.assertEqual(p.ticks(3000), [0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2700, 3000])

    def test_step_grows_so_there_are_not_too_many(self) -> None:
        self.assertLessEqual(len(p.ticks(4 * 3600)), 25)

    def test_short_audio_gets_a_finer_step(self) -> None:
        self.assertEqual(p.ticks(100)[:3], [0, 5, 10])


class BuildSvgTest(unittest.TestCase):
    def build(self, **kw: Any) -> str:
        series = [
            p.Series("begin.wav", [0.0, 0.5, 1.0], [(2.0, 1.0)]),
            p.Series("end.wav first ¼", [0.2, 0.1, 0.3], []),
        ]
        return p.build_svg(series, bucket_s=1.0, thresh=0.8, **kw)

    def test_is_well_formed_svg_with_a_polyline_per_series(self) -> None:
        root = ET.fromstring(self.build())
        self.assertEqual(root.tag, SVG + "svg")
        self.assertEqual(len(root.findall(f".//{SVG}polyline")), 2)

    def test_polylines_are_in_distinct_colours(self) -> None:
        root = ET.fromstring(self.build())
        colours = {e.get("stroke") for e in root.findall(f".//{SVG}polyline")}
        self.assertEqual(len(colours), 2)

    def test_legend_and_threshold_and_peak_labels_are_present(self) -> None:
        text = " ".join(t.text or "" for t in ET.fromstring(self.build()).iter(SVG + "text"))
        self.assertIn("begin.wav", text)
        self.assertIn("end.wav first ¼", text)
        self.assertIn("0:02 1.00", text)
        self.assertIn("0.8", text)

    def test_labels_are_escaped(self) -> None:
        series = [p.Series("a&b<c>.wav", [0.0, 1.0], [])]
        root = ET.fromstring(p.build_svg(series, bucket_s=1.0, thresh=0.8))
        self.assertIn("a&b<c>.wav", [t.text for t in root.iter(SVG + "text")])

    def test_has_a_dashed_threshold_line(self) -> None:
        root = ET.fromstring(self.build())
        self.assertTrue([e for e in root.iter(SVG + "line") if e.get("stroke-dasharray")])

    def test_each_series_line_and_peak_labels_share_a_group(self) -> None:
        root = ET.fromstring(self.build())
        groups = {g.get("id", ""): g for g in root.iter(SVG + "g")}
        self.assertEqual(sorted(groups), ["series-0", "series-1"])
        g0 = groups["series-0"]
        self.assertEqual(len(g0.findall(SVG + "polyline")), 1)
        self.assertIn("0:02 1.00", [x.text for x in g0.iter(SVG + "text")])


class EncodeScoresTest(unittest.TestCase):
    def test_round_trips_to_within_half_a_step_and_clips_to_0_1(self) -> None:
        ys = [0.0, 0.5, 0.123, 1.0, -0.3, 1.2]
        raw = base64.b64decode(p.encode_scores(ys))
        back = [b / 255 for b in raw]
        self.assertEqual(len(back), len(ys))
        for got, want in zip(back, [0.0, 0.5, 0.123, 1.0, 0.0, 1.0], strict=True):
            self.assertAlmostEqual(got, want, delta=0.5 / 255)


def payload_of(doc: str) -> str:
    m = re.search(r'<script type="application/json" id="cue-data">(.*?)</script>', doc, re.S)
    assert m, "no cue-data script in the page"
    return m.group(1)


class BuildHtmlTest(unittest.TestCase):
    def build(self) -> str:
        series = [
            p.Series("begin.wav", [0.0, 1.0], [(1.0, 1.0)], spacing_s=12.0),
            p.Series("a&b</script><c>.wav", [0.2, 0.1], []),
        ]
        return p.build_html(series, bucket_s=0.05, thresh=0.8, title="ep<1>.mp3", duration=0.1)

    def test_is_one_page_with_the_payload_and_the_script_inlined(self) -> None:
        doc = self.build()
        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertIn("CuePlot", doc)  # plot.js, inlined
        self.assertNotIn("<script src", doc)
        self.assertNotIn("<link", doc)

    def test_payload_carries_each_series(self) -> None:
        data = json.loads(payload_of(self.build()))
        self.assertEqual(
            (data["title"], data["bucket_s"], data["thresh"], data["duration"]), ("ep<1>.mp3", 0.05, 0.8, 0.1)
        )
        labels = [s["label"] for s in data["series"]]
        self.assertEqual(labels, ["begin.wav", "a&b</script><c>.wav"])
        self.assertEqual([s["spacing_s"] for s in data["series"]], [12.0, p.LABEL_SPACING_S])
        self.assertEqual(len({s["colour"] for s in data["series"]}), 2)
        self.assertEqual(list(base64.b64decode(data["series"][0]["scores"])), [0, 255])

    def test_payload_cannot_close_its_script_tag(self) -> None:
        self.assertNotIn("</", payload_of(self.build()))

    def test_payload_has_no_markup_at_all(self) -> None:
        # "<!--" then "<script" puts the parser in a state where the real
        # </script> no longer closes the element; escaping "</" alone misses it.
        label = "x<!--<script>.wav"
        doc = p.build_html([p.Series(label, [0.5], [])], bucket_s=0.05, thresh=0.8, title="t")
        self.assertNotIn("<", payload_of(doc))
        self.assertEqual(json.loads(payload_of(doc))["series"][0]["label"], label)

    def test_title_is_escaped(self) -> None:
        doc = self.build()
        self.assertIn("<title>ep&lt;1&gt;.mp3", doc)


class DefaultBucketTest(unittest.TestCase):
    def test_fine_for_html_and_coarse_for_svg(self) -> None:
        self.assertEqual(p.default_bucket("html"), 0.05)
        self.assertEqual(p.default_bucket("svg"), 1.0)


class OutputFormatTest(unittest.TestCase):
    def test_svg_by_extension_otherwise_html(self) -> None:
        self.assertEqual(p.output_format("x/plot.svg"), "svg")
        self.assertEqual(p.output_format("plot.SVG"), "svg")
        self.assertEqual(p.output_format("plot.html"), "html")
        self.assertEqual(p.output_format("plot"), "html")


if __name__ == "__main__":
    unittest.main()
