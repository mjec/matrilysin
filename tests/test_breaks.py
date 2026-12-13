"""Tests for finding an episode's breaks: cue clips in, matches and cuts out.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import dataclasses
import unittest
from unittest import mock

import numpy as np

from matrilysin import breaks, config, match
from matrilysin.plan import Cut

RATE = 1000


SHOW = config.Show(
    name="s",
    feed="https://f.example/rss",
    cues={},  # find_breaks is given the clips, never reads them
    max_head=None,
    max_break=100,
    max_tail=None,
    thresh=0.8,
    rescue_thresh=0.8,
    clear_zone=5,
    min_gap=5,
    episodes=1,
)


class FindBreaksTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(3)
        self.begin = 300 * rng.standard_normal(2 * RATE)
        self.end = 300 * rng.standard_normal(2 * RATE)
        self.hay = 3000 * rng.standard_normal(200 * RATE)
        self.put(self.begin, 40)
        self.put(self.end, 100)
        self.needles = breaks.needles_from({"begin": self.begin, "end": self.end})

    def put(self, clip: match.Audio, at: float) -> None:
        i = int(at * RATE)
        self.hay[i : i + clip.size] = clip

    def test_a_break_runs_from_the_begin_cue_to_the_end_of_the_end_cue(self) -> None:
        found = breaks.find_breaks(self.hay, self.needles, SHOW, RATE)
        self.assertEqual(found.duration, 200)
        self.assertEqual([(m.start, m.end) for m in found.matches["begin"]], [(40, 42)])
        self.assertEqual([(m.start, m.end) for m in found.matches["end"]], [(100, 102)])
        self.assertEqual(found.cuts, [Cut(40, 102, "break")])
        self.assertEqual(found.notes, [])

    def test_a_voiced_over_begin_is_rescued_by_its_far_quarter(self) -> None:
        # The host talks over the start of the begin cue: only its last quarter
        # is clean, so the whole clip misses and the cut starts at that quarter.
        rng = np.random.default_rng(4)
        self.hay[40 * RATE : int(41.5 * RATE)] = 3000 * rng.standard_normal(int(1.5 * RATE))
        found = breaks.find_breaks(self.hay, self.needles, SHOW, RATE)
        self.assertEqual(found.matches["begin"], [])
        self.assertLess(found.best_miss["begin"], 0.8)
        self.assertEqual([(m.start, m.end) for m in found.partials["begin"]], [(41.5, 42)])
        self.assertEqual(found.cuts, [Cut(41.5, 102, "break")])

    def test_the_shows_merge_gap_reaches_the_planner(self) -> None:
        with mock.patch.object(breaks, "plan_cuts", return_value=([], [])) as planned:
            breaks.find_breaks(self.hay, self.needles, dataclasses.replace(SHOW, merge_gap=7), RATE)
        self.assertEqual(planned.call_args.kwargs["merge_gap"], 7)

    def test_no_cues_found_cuts_nothing(self) -> None:
        rng = np.random.default_rng(5)
        hay = 3000 * rng.standard_normal(200 * RATE)
        found = breaks.find_breaks(hay, self.needles, SHOW, RATE)
        self.assertEqual(found.cuts, [])
        self.assertEqual(set(found.best_miss), {"begin", "end"})


class NeedlesFromTest(unittest.TestCase):
    def test_far_quarters_of_begin_end_and_bumper_by_the_edge_they_find(self) -> None:
        rng = np.random.default_rng(6)
        clips = {k: rng.standard_normal(4 * RATE) for k in ("begin", "end", "bumper", "tail")}
        needles = breaks.needles_from(clips)
        self.assertIs(needles.clips, clips)

        def quarter(kind: str, clip: str) -> match.Audio:
            return match.far_quarter(kind, clips[clip])[0]

        self.assertEqual(len(needles.quarters["begin"]), 2)
        self.assertEqual(len(needles.quarters["end"]), 2)
        for kind in ("begin", "end"):
            for got, clip in zip(needles.quarters[kind], (kind, "bumper"), strict=True):
                np.testing.assert_array_equal(got, quarter(kind, clip))

    def test_no_begin_end_or_bumper_clip_means_no_quarters(self) -> None:
        needles = breaks.needles_from({"tail": np.zeros(RATE)})
        self.assertEqual(needles.quarters, {"begin": [], "end": []})


if __name__ == "__main__":
    unittest.main()
