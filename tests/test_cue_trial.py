"""Tests for cue_trial's matcher, cut planning and parsing.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""
import datetime
import os
import sys
import tempfile
import unittest
from typing import Any, ClassVar

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cue_trial as c

UTC = datetime.UTC


def ep(day: int, title: str = "t", guid: str | None = None) -> c.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return c.Episode(
        guid=guid or f"g{day}",
        title=title,
        published=published.isoformat(),
        url=f"https://cdn.example/{day}.mp3",
    )


def m(start: float, end: float, score: float = 1.0) -> c.Match:
    return c.Match(start, end, score)


FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
<channel>
  <title>Show</title>
  <item>
    <title>Older one</title>
    <guid isPermaLink="false">abc-1</guid>
    <pubDate>Mon, 01 Dec 2026 10:00:00 +0000</pubDate>
    <enclosure url="https://cdn.example/a.mp3?tracking=1" length="1" type="audio/mpeg"/>
  </item>
  <item>
    <title>Newer one</title>
    <guid>abc-2</guid>
    <pubDate>Mon, 08 Dec 2026 10:00:00 -0500</pubDate>
    <enclosure url="https://cdn.example/b.m4a" length="1" type="audio/mp4"/>
  </item>
  <item>
    <title>Trailer, no audio</title>
    <guid>abc-3</guid>
    <pubDate>Tue, 09 Dec 2026 10:00:00 +0000</pubDate>
  </item>
</channel>
</rss>
"""


class FindCueTest(unittest.TestCase):
    RATE = 1000

    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        # A cue 20 dB quieter than the "show": the case cutbynoise's unnormalised score missed.
        self.cue = 300 * rng.standard_normal(2 * self.RATE)
        self.hay = 3000 * rng.standard_normal(120 * self.RATE)
        for at in (30, 80):
            self.hay[at * self.RATE:at * self.RATE + self.cue.size] = self.cue

    def test_finds_a_quiet_cue_in_loud_audio_with_a_score_near_one(self) -> None:
        matches, best_miss = c.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([(x.start, x.end) for x in matches], [(30.0, 32.0), (80.0, 82.0)])
        for x in matches:
            self.assertGreater(x.score, 0.99)
        self.assertLess(best_miss, 0.2)

    def test_a_partial_cue_scores_lower_than_a_whole_one(self) -> None:
        self.hay[80 * self.RATE + self.RATE:80 * self.RATE + self.cue.size] = 0  # second half gone
        matches, best_miss = c.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [30.0])
        self.assertGreater(best_miss, 0.5)

    def test_digital_silence_scores_zero_not_nan(self) -> None:
        hay = np.zeros(10 * self.RATE)
        hay[5 * self.RATE:5 * self.RATE + self.cue.size] = self.cue
        matches, best_miss = c.find_cue(hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [5.0])
        self.assertFalse(np.isnan(best_miss))


class SimilarityTest(unittest.TestCase):
    RATE = 1000

    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.cue = 300 * rng.standard_normal(self.RATE)
        self.hay = 3000 * rng.standard_normal(20 * self.RATE)
        self.hay[5 * self.RATE:6 * self.RATE] = self.cue

    def test_one_score_per_lag_and_a_cue_scores_one_at_its_position(self) -> None:
        score = c.similarity(self.hay, self.cue)
        self.assertEqual(score.size, self.hay.size - self.cue.size + 1)
        self.assertAlmostEqual(score[5 * self.RATE], 1.0, places=6)
        self.assertEqual(int(np.argmax(score)), 5 * self.RATE)
        self.assertLess(np.abs(np.delete(score, 5 * self.RATE)).max(), 0.5)

    def test_near_silent_windows_score_zero_not_nan(self) -> None:
        hay = np.zeros(10 * self.RATE)
        hay[5 * self.RATE:6 * self.RATE] = self.cue
        score = c.similarity(hay, self.cue)
        self.assertFalse(np.isnan(score).any())
        self.assertEqual(score[0], 0.0)
        self.assertAlmostEqual(score[5 * self.RATE], 1.0, places=6)

    def test_chunked_scores_match_unchunked_across_boundaries(self) -> None:
        whole = c.similarity(self.hay, self.cue, chunk=10**9)
        # chunks of 5.5 s put a boundary inside the cue; 0.3 s is shorter than the cue itself
        for chunk in (5500, 300):
            chunked = c.similarity(self.hay, self.cue, chunk=chunk)
            self.assertEqual(chunked.shape, whole.shape)
            np.testing.assert_allclose(chunked, whole, atol=1e-5)

    def test_scores_are_float32_and_int16_audio_works(self) -> None:
        score = c.similarity(self.hay.astype(np.int16), self.cue.astype(np.int16))
        self.assertEqual(score.dtype, np.float32)
        self.assertGreater(score[5 * self.RATE], 0.999)

    def test_hay_shorter_than_cue_gives_no_scores(self) -> None:
        self.assertEqual(c.similarity(self.cue[:10], self.cue).size, 0)


class PoolMaxTest(unittest.TestCase):
    def test_max_and_its_exact_position_per_block(self) -> None:
        score = np.array([0.1, 0.9, 0.2, 0.3, 0.8, 0.4, 0.5], dtype=np.float32)
        values, positions = c.pool_max(score, 3)
        np.testing.assert_allclose(values, [0.9, 0.8, 0.5])
        self.assertEqual(positions.tolist(), [1, 4, 6])

    def test_exact_multiple_and_empty(self) -> None:
        values, positions = c.pool_max(np.array([0.2, 0.1, 0.3, 0.4], dtype=np.float32), 2)
        self.assertEqual(positions.tolist(), [0, 3])
        values, positions = c.pool_max(np.zeros(0, dtype=np.float32), 2)
        self.assertEqual((values.size, positions.size), (0, 0))


class FarQuarterTest(unittest.TestCase):
    def test_begin_keeps_its_last_quarter_and_end_its_first(self) -> None:
        cue = np.arange(8.0)
        sub, offset = c.far_quarter("begin", cue)
        self.assertEqual((sub.tolist(), offset), ([6.0, 7.0], 6))
        sub, offset = c.far_quarter("end", cue)
        self.assertEqual((sub.tolist(), offset), ([0.0, 1.0], 0))


class PlanCutsTest(unittest.TestCase):
    LIMITS: ClassVar[dict[str, Any]] = {"max_head": 120, "max_break": 300, "max_tail": 200, "thresh": 0.8,
                                        "rescue_thresh": 0.8, "clear_zone": 30, "min_gap": 30}

    def plan(self, duration: float = 3000, partials: dict[str, list[c.Match]] | None = None,
             **matches: list[c.Match]) -> tuple[list[c.Cut], list[str]]:
        return c.plan_cuts(matches, partials or {}, duration, **self.LIMITS)

    def test_breaks_run_from_the_start_of_begin_to_the_end_of_end(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104), m(1000, 1004)], end=[m(300, 302), m(1200, 1202)])
        self.assertEqual(cuts, [c.Cut(100, 302, "break"), c.Cut(1000, 1202, "break")])
        self.assertEqual(notes, [])

    def test_begin_without_end_is_left_in(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"begin at 1:40 has no end")

    def test_break_longer_than_max_break_is_left_in(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[m(500, 502)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"402 s.*max_break 300")

    def test_two_begins_pair_the_later_one(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104), m(200, 204)], end=[m(300, 302)])
        self.assertEqual(cuts, [c.Cut(200, 302, "break")])
        self.assertRegex(notes[0], r"begin at 1:40 has no end")

    def test_end_without_begin_is_noted(self) -> None:
        cuts, notes = self.plan(begin=[], end=[m(300, 302)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 5:00 has no begin")

    def test_head_cuts_from_zero_to_the_end_of_the_first_head_cue(self) -> None:
        cuts, notes = self.plan(head=[m(60, 63), m(90, 93)])
        self.assertEqual(cuts, [c.Cut(0, 63, "head")])
        self.assertRegex(notes[0], r"head at 1:30 ignored")

    def test_head_past_max_head_is_ignored(self) -> None:
        cuts, notes = self.plan(head=[m(500, 503)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"head at 8:20.*max_head 120")

    def test_tail_cuts_from_its_start_to_the_end_of_file(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[m(300, 302)], tail=[m(2900, 2903)])
        self.assertEqual(cuts, [c.Cut(100, 302, "break"), c.Cut(2900, 3000, "tail")])
        self.assertEqual(notes, [])

    def test_tail_wins_over_begin_and_end_matches_after_it(self) -> None:
        # the tail is decided first; a begin/end inside it can no longer block it
        cuts, notes = self.plan(duration=1000, begin=[m(900, 904)], end=[m(950, 952)],
                                tail=[m(850, 853)])
        self.assertEqual(cuts, [c.Cut(850, 1000, "tail")])
        self.assertEqual(notes, ["ignored 2 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_begin_and_end_in_the_clear_zone_before_the_tail_are_ignored(self) -> None:
        # Behind the Bastards: the tail bumper also holds the break sting
        cuts, notes = self.plan(duration=3478, begin=[m(158, 160), m(3318, 3320), m(3320, 3322)],
                                end=[m(290, 293), m(3319, 3322)], tail=[m(3320, 3325)])
        self.assertEqual(cuts, [c.Cut(158, 293, "break"), c.Cut(3320, 3478, "tail")])
        self.assertEqual(notes, ["ignored 3 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_begin_and_end_in_the_clear_zone_after_the_head_are_ignored(self) -> None:
        cuts, notes = self.plan(head=[m(0, 5.5)], begin=[m(3, 5), m(158, 160)], end=[m(30, 33), m(290, 293)])
        self.assertEqual(cuts, [c.Cut(0, 5.5, "head"), c.Cut(158, 293, "break")])
        self.assertEqual(notes, ["ignored 2 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_rescue_quarters_in_the_clear_zone_are_ignored_too(self) -> None:
        cuts, _ = self.plan(duration=1000, end=[m(700, 702)], begin=[], tail=[m(900, 903)],
                                partials={"end": [m(880, 881, 1.0)], "begin": [m(500, 501, 1.0)]})
        self.assertEqual(cuts, [c.Cut(500, 702, "break"), c.Cut(900, 1000, "tail")])

    def test_a_head_past_max_head_leaves_only_the_file_edge_clear_zone(self) -> None:
        cuts, _ = self.plan(head=[m(500, 503)], begin=[m(510, 512)], end=[m(600, 602)])
        self.assertEqual(cuts, [c.Cut(510, 602, "break")])

    def test_tail_further_than_max_tail_from_the_end_is_ignored(self) -> None:
        cuts, notes = self.plan(tail=[m(1000, 1003)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"2000 s.*max_tail 200")

    def test_nothing_matched_means_nothing_cut(self) -> None:
        self.assertEqual(self.plan(head=[], begin=[], end=[], tail=[]), ([], []))

    def test_end_without_begin_is_rescued_by_a_begin_far_quarter(self) -> None:
        # the host talks over the start of the begin bumper; its last quarter is clean
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(913, 914, 0.97)]})
        self.assertEqual(cuts, [c.Cut(913, 1091, "break")])
        self.assertEqual(notes, ["begin rescued at 15:13 (last quarter 0.97) for end at 18:09"])

    def test_rescue_takes_the_strongest_candidate(self) -> None:
        # a rhythmic bumper also scores well one beat either side of the real position
        cuts, _ = self.plan(end=[m(1089, 1091)], begin=[],
                            partials={"begin": [m(912, 913, 0.9), m(913, 914, 1.0), m(914, 915, 0.9)]})
        self.assertEqual(cuts, [c.Cut(913, 1091, "break")])

    def test_no_rescue_further_back_than_max_break(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(700, 701, 1.0)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_no_rescue_across_another_strong_cue(self) -> None:
        # the candidate sits inside the earlier break; the window starts at that break's end
        cuts, notes = self.plan(begin=[m(100, 104)], end=[m(300, 302), m(380, 382)],
                                partials={"begin": [m(250, 251, 1.0)]})
        self.assertEqual(cuts, [c.Cut(100, 302, "break")])
        self.assertRegex(notes[0], r"end at 6:20 has no begin")

    def test_begin_without_end_is_rescued_by_an_end_far_quarter(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[], partials={"end": [m(280, 280.5, 0.95)]})
        self.assertEqual(cuts, [c.Cut(100, 280.5, "break")])
        self.assertEqual(notes, ["end rescued at 4:40 (first quarter 0.95) for begin at 1:40"])

    def test_far_quarter_below_rescue_thresh_is_not_enough(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(913, 914, 0.5)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_far_quarters_alone_cut_nothing(self) -> None:
        cuts, notes = self.plan(begin=[], end=[], partials={"begin": [m(100, 101, 1.0)],
                                                            "end": [m(280, 281, 1.0)]})
        self.assertEqual((cuts, notes), ([], []))

    def test_a_bumper_clip_opens_and_closes_breaks_in_turn(self) -> None:
        # Behind the Bastards: the same sting opens and closes every break, matching
        # a few times over within seconds
        hits = [m(153, 156.35, 0.85), m(158, 161.35, 0.99), m(290, 293.35, 0.99),
                m(1718, 1721.35, 0.9), m(1722, 1725.35, 0.99), m(1919, 1922.35, 0.99)]
        cuts, notes = self.plan(bumper=hits)
        # each bumper is its strongest match
        self.assertEqual(cuts, [c.Cut(158, 293.35, "break"), c.Cut(1722, 1922.35, "break")])
        self.assertEqual(notes, [])

    def test_a_missed_bumper_resyncs_at_max_break(self) -> None:
        bumpers = [150, 1720, 1920]  # the bumper closing the first break was missed
        cuts, notes = self.plan(bumper=[m(t, t + 2) for t in bumpers])
        self.assertEqual(cuts, [c.Cut(1720, 1922, "break")])
        self.assertRegex(notes[0], r"bumper at 2:30 to bumper at 28:40 .*longer than max_break 300 s; left in")

    def test_a_lone_bumper_is_rescued_as_either_edge(self) -> None:
        # an unpaired bumper tries the closing quarter after it, then the opening
        # quarter before it
        cuts, notes = self.plan(bumper=[m(1000, 1003)],
                                partials={"begin": [m(800, 801, 0.9)], "end": []})
        self.assertEqual(cuts, [c.Cut(800, 1003, "break")])
        self.assertRegex(notes[0], r"begin rescued at 13:20 .* for bumper at 16:40")

    def test_a_lone_bumper_with_no_rescue_is_left_in(self) -> None:
        cuts, notes = self.plan(bumper=[m(1000, 1003)])
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 16:40 has no partner; left in"])

    def test_a_begin_clip_alongside_a_bumper_clip_only_opens(self) -> None:
        # Galton: the first break opens with a network tag, not the sting
        cuts, notes = self.plan(begin=[m(160, 162)], bumper=[m(291, 294), m(1757, 1760), m(1964, 1967)])
        self.assertEqual(cuts, [c.Cut(160, 294, "break"), c.Cut(1757, 1967, "break")])
        self.assertEqual(notes, [])

    def test_a_begin_next_to_a_bumper_is_one_bumper_starting_at_the_begin(self) -> None:
        cuts, notes = self.plan(begin=[m(1755, 1757)], bumper=[m(1758, 1761), m(1964, 1967)])
        self.assertEqual(cuts, [c.Cut(1755, 1967, "break")])
        self.assertEqual(notes, [])

    def test_an_open_break_within_max_tail_of_the_end_runs_to_the_end(self) -> None:
        cuts, notes = self.plan(bumper=[m(1000, 1003), m(1200, 1203), m(2850, 2853)])
        self.assertEqual(cuts, [c.Cut(1000, 1203, "break"), c.Cut(2850, 3000, "tail")])
        self.assertEqual(notes, ["bumper at 47:30 has no partner; cut to the end of the file, "
                                 "150 s, within max_tail 200 s"])

    def test_an_open_begin_within_max_tail_of_the_end_runs_to_the_end(self) -> None:
        cuts, notes = self.plan(begin=[m(2850, 2853)], end=[])
        self.assertEqual(cuts, [c.Cut(2850, 3000, "tail")])
        self.assertRegex(notes[0], r"begin at 47:30 has no end; cut to the end of the file")

    def test_an_open_break_further_than_max_tail_from_the_end_is_left_in(self) -> None:
        cuts, notes = self.plan(bumper=[m(2700, 2703)])
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 45:00 has no partner; left in"])

    def test_an_open_break_is_not_cut_to_the_end_without_max_tail(self) -> None:
        limits: dict[str, Any] = {**self.LIMITS, "max_tail": None}
        cuts, notes = c.plan_cuts({"bumper": [m(2850, 2853)]}, {}, 3000, **limits)
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 47:30 has no partner; left in"])

    def test_a_missing_limit_cuts_nothing(self) -> None:
        # load_shows requires each configured cue's limit; should one slip through, leave the audio in
        limits: dict[str, Any] = {**self.LIMITS, "max_head": None, "max_break": None}
        cuts, _ = c.plan_cuts({"head": [m(60, 63)], "begin": [m(100, 104)], "end": [m(300, 302)]},
                              {"end": [m(280, 281)]}, 3000, **limits)
        self.assertEqual(cuts, [])

    def test_only_the_last_open_break_runs_to_the_end(self) -> None:
        # a begin replaced by a later one never runs to the end
        cuts, notes = self.plan(begin=[m(2820, 2822), m(2880, 2882)], end=[])
        self.assertEqual(cuts, [c.Cut(2880, 3000, "tail")])
        self.assertEqual(notes[0], "begin at 47:00 has no end; left in")

    def test_a_begin_end_bumper_matching_both_clips_takes_the_stronger_role(self) -> None:
        # Money Stuff's begin and end stings differ but sound alike
        cuts, notes = self.plan(begin=[m(100, 104, 0.95), m(300, 304, 0.82)],
                                end=[m(101, 103, 0.85), m(300, 302, 0.97)])
        self.assertEqual(cuts, [c.Cut(100, 302, "break")])
        self.assertEqual(notes, ["bumper at 1:40 matched begin 0.95 and end 0.85; taken as begin",
                                 "bumper at 5:00 matched begin 0.82 and end 0.97; taken as end"])

    def test_a_begin_cannot_close_a_break_nor_an_end_open_one(self) -> None:
        # when each takes one role, end-begin-end can only pair the last two
        cuts, notes = self.plan(begin=[m(500, 502, 0.9)], end=[m(100, 102), m(499, 501, 0.85), m(700, 702)])
        self.assertEqual(cuts, [c.Cut(500, 702, "break")])
        self.assertEqual(notes[0], "bumper at 8:19 matched begin 0.90 and end 0.85; taken as begin")
        self.assertRegex(notes[1], r"end at 1:40 has no begin")

    def test_events_within_min_gap_of_each_other_are_all_dropped(self) -> None:
        # two stings 15 s apart: neither is a believable break edge
        cuts, notes = self.plan(begin=[m(100, 102), m(115, 117)], end=[m(300, 302)])
        self.assertEqual(cuts, [])
        self.assertEqual(notes[0], "dropped 2 begin/end event(s) less than 30 s from another")
        self.assertRegex(notes[1], r"end at 5:00 has no begin")

    def test_matches_a_few_seconds_apart_are_one_event(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 102, 0.85), m(106, 108, 0.95)], end=[m(300, 302)])
        self.assertEqual(cuts, [c.Cut(106, 302, "break")])
        self.assertEqual(notes, [])

    def test_a_rescue_cannot_make_a_break_shorter_than_min_gap(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(1070, 1071, 1.0)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_without_a_head_the_clear_zone_runs_from_the_start_of_the_file(self) -> None:
        # Galton: no head matched, and the intro sting matched begin and end
        cuts, notes = self.plan(begin=[m(3, 4.7), m(9, 10.7), m(14, 15.7), m(157, 158.7)],
                                end=[m(9, 12.35), m(291, 294.35)])
        self.assertEqual(cuts, [c.Cut(157, 294.35, "break")])
        self.assertEqual(notes, ["ignored 4 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_without_a_tail_the_clear_zone_runs_to_the_end_of_the_file(self) -> None:
        cuts, notes = self.plan(duration=1000, begin=[m(500, 502), m(985, 987)], end=[m(700, 702)])
        self.assertEqual(cuts, [c.Cut(500, 702, "break")])
        self.assertEqual(notes, ["ignored 1 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_full_matches_below_thresh_are_ignored(self) -> None:
        cuts, notes = self.plan(head=[m(60, 63, 0.5)], begin=[m(100, 104, 0.5)], end=[m(280, 282, 0.5)],
                                tail=[m(2900, 2903, 0.5)])
        self.assertEqual((cuts, notes), ([], []))


class KeepSegmentsTest(unittest.TestCase):
    def test_complement_of_cuts(self) -> None:
        cuts = [c.Cut(0, 10, "head"), c.Cut(100, 200, "break"), c.Cut(250, 300, "tail")]
        self.assertEqual(c.keep_segments(cuts, 300), [(10, 100), (200, 250)])

    def test_no_cuts_keeps_everything(self) -> None:
        self.assertEqual(c.keep_segments([], 300), [(0, 300)])


class CutPointsTest(unittest.TestCase):
    def test_join_positions_shift_by_everything_removed_before(self) -> None:
        cuts = [c.Cut(10.0, 100.0, "break"), c.Cut(500.0, 600.0, "break")]
        # first join at 10; second at 500 - 90 removed = 410
        self.assertEqual(c.cut_points_in_output(cuts), [10.0, 410.0])


class ParseFeedTest(unittest.TestCase):
    def test_returns_episodes_newest_first_and_skips_items_without_audio(self) -> None:
        eps = c.parse_feed(FEED)
        self.assertEqual([e.guid for e in eps], ["abc-2", "abc-1"])
        self.assertEqual(eps[0].title, "Newer one")
        self.assertEqual(eps[0].url, "https://cdn.example/b.m4a")
        self.assertEqual(eps[0].published, "2026-12-08T10:00:00-05:00")

    def test_rejects_a_feed_with_no_episodes(self) -> None:
        with self.assertRaisesRegex(ValueError, "no items with an enclosure"):
            c.parse_feed(b"<rss><channel><title>x</title></channel></rss>")


class PickSpreadTest(unittest.TestCase):
    def test_spreads_over_the_window_including_newest_and_oldest(self) -> None:
        eps = [ep(d) for d in range(300, -1, -10)]  # newest first, 31 episodes
        picked = c.pick_spread(eps, n=4, window_days=365)
        self.assertEqual([e.guid for e in picked], ["g300", "g200", "g100", "g0"])

    def test_ignores_episodes_older_than_the_window(self) -> None:
        eps = [ep(d) for d in (400, 390, 380, 10)]
        picked = c.pick_spread(eps, n=5, window_days=30)
        self.assertEqual([e.guid for e in picked], ["g400", "g390", "g380"])

    def test_n_of_one_is_the_newest(self) -> None:
        eps = [ep(d) for d in (30, 20, 10)]
        self.assertEqual([e.guid for e in c.pick_spread(eps, n=1, window_days=365)], ["g30"])


class EpisodeFilenameTest(unittest.TestCase):
    def test_date_and_slug_and_extension_from_url_path(self) -> None:
        e = c.Episode(guid="x", title="Ep. 12: Money & Stuff!", published="2026-12-08T10:00:00-05:00",
                      url="https://cdn.example/path/file.M4A?x=1")
        self.assertEqual(c.episode_filename(e), "2026-12-08-ep-12-money-stuff.m4a")

    def test_defaults_to_mp3_and_truncates_long_titles(self) -> None:
        e = c.Episode(guid="x", title="a" * 200, published="2026-12-08T10:00:00+00:00",
                      url="https://cdn.example/stream")
        name = c.episode_filename(e)
        self.assertTrue(name.endswith(".mp3"))
        self.assertLessEqual(len(name), 80)


class FormatTimestampTest(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(c.fmt_ts(5.4), "0:05")
        self.assertEqual(c.fmt_ts(3725.0), "1:02:05")
        self.assertEqual(c.fmt_ts(605.0), "10:05")


class LoadShowsTest(unittest.TestCase):
    def write(self, text: str) -> tuple[str, str]:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "shows.toml")
        with open(p, "w") as f:
            f.write(text)
        return d, p

    def test_paths_resolve_against_the_workdir_and_defaults_fill_in(self) -> None:
        d, p = self.write('[money-stuff]\nfeed = "https://f.example/rss"\n'
                          'begin = "cues/b.wav"\nend = "cues/e.wav"\nmax_break = 240\n'
                          'tail = "cues/t.wav"\nmax_tail = 180\n')
        s = c.load_shows(p)["money-stuff"]
        self.assertEqual(s.cues, {"begin": os.path.join(d, "cues/b.wav"),
                                  "end": os.path.join(d, "cues/e.wav"),
                                  "tail": os.path.join(d, "cues/t.wav")})
        self.assertEqual((s.max_head, s.max_break, s.max_tail), (None, 240, 180))
        self.assertEqual(s.thresh, c.DEFAULT_THRESH)
        self.assertEqual(s.rescue_thresh, c.DEFAULT_RESCUE_THRESH)
        self.assertEqual(s.min_gap, c.DEFAULT_MIN_GAP)
        self.assertEqual(s.clear_zone, c.DEFAULT_CLEAR_ZONE)
        self.assertEqual(s.episodes, c.DEFAULT_EPISODES)

    def test_exclude_drops_episodes_whose_title_matches_anywhere_ignoring_case(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "could happen here|^best of"\n')
        s = c.load_shows(p)["bb"]
        eps = [ep(1, "Part One: Galton"), ep(2, "IT COULD HAPPEN HERE Weekly 212"), ep(3, "Best Of: Sylvia"),
               ep(4, "The best of times")]
        self.assertEqual([e.title for e in c.without_excluded(s, eps)], ["Part One: Galton", "The best of times"])

    def test_without_exclude_every_episode_stays(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = c.load_shows(p)["bb"]
        self.assertIsNone(s.exclude)
        self.assertEqual(c.without_excluded(s, [ep(1), ep(2)]), [ep(1), ep(2)])

    def test_exclude_must_be_a_valid_regex(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "part (one"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*exclude 'part \(one' is not a valid regex"):
            c.load_shows(p)

    def test_a_cue_needs_its_limit(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nhead = "h.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'head' needs 'max_head'"):
            c.load_shows(p)

    def test_bumper_is_one_clip_for_both_edges_of_a_break(self) -> None:
        d, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\nmax_break = 300\n')
        self.assertEqual(c.load_shows(p)["bb"].cues, {"bumper": os.path.join(d, "s.wav")})

    def test_bumper_needs_max_break(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'bumper' needs 'max_break'"):
            c.load_shows(p)

    def test_a_bumper_clip_can_have_a_begin_or_end_clip_alongside(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\nbegin = "b.wav"\nmax_break = 300\n'
                          'max_tail = 420\n')
        s = c.load_shows(p)["bb"]
        self.assertEqual(set(s.cues), {"bumper", "begin"})
        self.assertEqual(s.max_tail, 420)

    def test_begin_and_end_come_together(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbegin = "b.wav"\nmax_break = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'begin' and 'end' go together, unless there is a 'bumper'"):
            c.load_shows(p)

    def test_at_least_one_cue(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*at least one cue"):
            c.load_shows(p)

    def test_missing_feed_names_the_show(self) -> None:
        _, p = self.write('[bb]\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'feed'"):
            c.load_shows(p)

    def test_thresholds_must_be_between_zero_and_one(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nrescue_thresh = 1.5\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*rescue_thresh 1.5 must be above 0 and at most 1"):
            c.load_shows(p)

    def test_unknown_key_is_an_error(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nthreshold = 0.5\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'threshold'"):
            c.load_shows(p)

    def test_show_names_must_be_safe_directory_names(self) -> None:
        _, p = self.write('["../evil"]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, "show name"):
            c.load_shows(p)


if __name__ == "__main__":
    unittest.main()
