"""Tests for finding an episode's breaks: cue clips in, matches and cuts out.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import dataclasses
import os
import tempfile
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


class FindAdsTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.ads = {name: 3000 * rng.standard_normal(20 * RATE) for name in ("a.wav", "b.wav")}
        self.hay = 3000 * rng.standard_normal(200 * RATE)
        for name, at in (("a.wav", 0), ("a.wav", 150), ("b.wav", 60)):
            self.hay[at * RATE : (at + 20) * RATE] = self.ads[name]

    def test_each_whole_ad_is_cut_and_noted_by_name(self) -> None:
        # Even at the file's edge, and with no other cue configured.
        found = breaks.find_breaks(self.hay, breaks.needles_from({}, self.ads), SHOW, RATE)
        self.assertEqual(found.cuts, [Cut(0, 20, "ad"), Cut(60, 80, "ad"), Cut(150, 170, "ad")])
        self.assertEqual([(m.start, m.end) for m in found.matches["ad"]], [(0, 20), (60, 80), (150, 170)])
        self.assertLess(found.best_miss["ad"], 0.5)
        self.assertEqual(found.notes, ["ad at 0:00 is a.wav", "ad at 1:00 is b.wav", "ad at 2:30 is a.wav"])

    def test_a_low_thresh_does_not_loosen_ads(self) -> None:
        rng = np.random.default_rng(8)
        self.hay[60 * RATE : 80 * RATE] += 3000 * rng.standard_normal(20 * RATE)  # scores about 0.7
        loose = dataclasses.replace(SHOW, thresh=0.4)
        found = breaks.find_breaks(self.hay, breaks.needles_from({}, self.ads), loose, RATE)
        self.assertEqual([c.start for c in found.cuts], [0, 150])

    def test_without_ads_there_is_no_ad_kind(self) -> None:
        found = breaks.find_breaks(self.hay, breaks.needles_from({"begin": self.ads["b.wav"]}), SHOW, RATE)
        self.assertEqual(set(found.matches), {"begin"})


class LoadNeedlesTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.show = dataclasses.replace(SHOW, ads=self.dir)

    def touch(self, *names: str) -> None:
        for name in names:
            with open(os.path.join(self.dir, name), "w"):
                pass

    def test_every_audio_file_in_the_ads_directory_is_an_ad(self) -> None:
        self.touch("b.wav", "a.MP3", "notes.txt", ".hidden.wav")
        os.mkdir(os.path.join(self.dir, "rejected.wav"))
        with mock.patch.object(breaks, "decode", return_value=np.ones(20 * match.RATE)) as decode:
            needles = breaks.load_needles(self.show)
        self.assertEqual(list(needles.ads), ["a.MP3", "b.wav"])
        self.assertEqual([c.args[0] for c in decode.call_args_list], [os.path.join(self.dir, n) for n in needles.ads])

    def test_an_ads_directory_with_no_clips_is_an_error(self) -> None:
        # fetch looks at each episode once: it would serve them all uncut.
        self.touch("notes.txt")
        with self.assertRaisesRegex(RuntimeError, "no ad clips"):
            breaks.load_needles(self.show)
        with self.assertRaisesRegex(RuntimeError, "no ad clips"):
            breaks.load_needles(dataclasses.replace(SHOW, ads=os.path.join(self.dir, "missing")))

    def test_a_clip_too_short_to_be_an_ad_is_an_error(self) -> None:
        # A sting saved here by mistake would be cut from the show each time.
        self.touch("sting.wav")
        with (
            mock.patch.object(breaks, "decode", return_value=np.ones(2 * match.RATE)),
            self.assertRaisesRegex(RuntimeError, r"sting\.wav is 2\.0 s"),
        ):
            breaks.load_needles(self.show)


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
