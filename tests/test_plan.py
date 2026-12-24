"""Tests for cut planning: from cue matches to cuts, and where the cuts join.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import unittest
from typing import Any, ClassVar

from matrilysin import plan
from matrilysin.match import Match


def m(start: float, end: float, score: float = 1.0) -> Match:
    return Match(start, end, score)


class PlanCutsTest(unittest.TestCase):
    LIMITS: ClassVar[dict[str, Any]] = {
        "max_head": 120,
        "max_break": 300,
        "max_tail": 200,
        "thresh": 0.8,
        "rescue_thresh": 0.8,
        "clear_zone": 30,
        "min_gap": 30,
    }

    def plan(
        self, duration: float = 3000, partials: dict[str, list[Match]] | None = None, **matches: list[Match]
    ) -> tuple[list[plan.Cut], list[str]]:
        return plan.plan_cuts(matches, partials or {}, duration, **self.LIMITS)

    def test_breaks_run_from_the_start_of_begin_to_the_end_of_end(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104), m(1000, 1004)], end=[m(300, 302), m(1200, 1202)])
        self.assertEqual(cuts, [plan.Cut(100, 302, "break"), plan.Cut(1000, 1202, "break")])
        self.assertEqual(notes, [])

    def test_merge_gap_decides_which_matches_are_one_bumper(self) -> None:
        # Two pieces of one sting, 8 s apart: two crowded bumpers at the default
        # gap, so both are dropped and nothing is cut; one bumper at 10 s.
        matches: dict[str, list[Match]] = {"bumper": [m(100, 103), m(111, 114), m(300, 303)]}
        cuts, notes = plan.plan_cuts(matches, {}, 3000, **self.LIMITS)
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], "less than 30 s from another")
        cuts, _ = plan.plan_cuts(matches, {}, 3000, **self.LIMITS, merge_gap=10)
        self.assertEqual(cuts, [plan.Cut(100, 303, "break")])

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
        self.assertEqual(cuts, [plan.Cut(200, 302, "break")])
        self.assertRegex(notes[0], r"begin at 1:40 has no end")

    def test_end_without_begin_is_noted(self) -> None:
        cuts, notes = self.plan(begin=[], end=[m(300, 302)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 5:00 has no begin")

    def test_head_cuts_from_zero_to_the_end_of_the_first_head_cue(self) -> None:
        cuts, notes = self.plan(head=[m(60, 63), m(90, 93)])
        self.assertEqual(cuts, [plan.Cut(0, 63, "head")])
        self.assertRegex(notes[0], r"head at 1:30 ignored")

    def test_head_past_max_head_is_ignored(self) -> None:
        cuts, notes = self.plan(head=[m(500, 503)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"head at 8:20.*max_head 120")

    def test_tail_cuts_from_its_start_to_the_end_of_file(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[m(300, 302)], tail=[m(2900, 2903)])
        self.assertEqual(cuts, [plan.Cut(100, 302, "break"), plan.Cut(2900, 3000, "tail")])
        self.assertEqual(notes, [])

    def test_tail_wins_over_begin_and_end_matches_after_it(self) -> None:
        # the tail is decided first; a begin/end inside it can no longer block it
        cuts, notes = self.plan(duration=1000, begin=[m(900, 904)], end=[m(950, 952)], tail=[m(850, 853)])
        self.assertEqual(cuts, [plan.Cut(850, 1000, "tail")])
        self.assertEqual(notes, ["ignored 2 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_begin_and_end_in_the_clear_zone_before_the_tail_are_ignored(self) -> None:
        # Behind the Bastards: the tail bumper also holds the break sting
        cuts, notes = self.plan(
            duration=3478,
            begin=[m(158, 160), m(3318, 3320), m(3320, 3322)],
            end=[m(290, 293), m(3319, 3322)],
            tail=[m(3320, 3325)],
        )
        self.assertEqual(cuts, [plan.Cut(158, 293, "break"), plan.Cut(3320, 3478, "tail")])
        self.assertEqual(notes, ["ignored 3 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_begin_and_end_in_the_clear_zone_after_the_head_are_ignored(self) -> None:
        cuts, notes = self.plan(head=[m(0, 5.5)], begin=[m(3, 5), m(158, 160)], end=[m(30, 33), m(290, 293)])
        self.assertEqual(cuts, [plan.Cut(0, 5.5, "head"), plan.Cut(158, 293, "break")])
        self.assertEqual(notes, ["ignored 2 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_rescue_quarters_in_the_clear_zone_are_ignored_too(self) -> None:
        cuts, _ = self.plan(
            duration=1000,
            end=[m(700, 702)],
            begin=[],
            tail=[m(900, 903)],
            partials={"end": [m(880, 881, 1.0)], "begin": [m(500, 501, 1.0)]},
        )
        self.assertEqual(cuts, [plan.Cut(500, 702, "break"), plan.Cut(900, 1000, "tail")])

    def test_a_head_past_max_head_leaves_only_the_file_edge_clear_zone(self) -> None:
        cuts, _ = self.plan(head=[m(500, 503)], begin=[m(510, 512)], end=[m(600, 602)])
        self.assertEqual(cuts, [plan.Cut(510, 602, "break")])

    def test_tail_further_than_max_tail_from_the_end_is_ignored(self) -> None:
        cuts, notes = self.plan(tail=[m(1000, 1003)])
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"2000 s.*max_tail 200")

    def test_nothing_matched_means_nothing_cut(self) -> None:
        self.assertEqual(self.plan(head=[], begin=[], end=[], tail=[]), ([], []))

    def test_end_without_begin_is_rescued_by_a_begin_far_quarter(self) -> None:
        # the host talks over the start of the begin bumper; its last quarter is clean
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(913, 914, 0.97)]})
        self.assertEqual(cuts, [plan.Cut(913, 1091, "break")])
        self.assertEqual(notes, ["begin rescued at 15:13 (last quarter 0.97) for end at 18:09"])

    def test_rescue_takes_the_strongest_candidate(self) -> None:
        # a rhythmic bumper also scores well one beat either side of the real position
        cuts, _ = self.plan(
            end=[m(1089, 1091)], begin=[], partials={"begin": [m(912, 913, 0.9), m(913, 914, 1.0), m(914, 915, 0.9)]}
        )
        self.assertEqual(cuts, [plan.Cut(913, 1091, "break")])

    def test_no_rescue_further_back_than_max_break(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(700, 701, 1.0)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_no_rescue_across_another_strong_cue(self) -> None:
        # the candidate sits inside the earlier break; the window starts at that
        # break's end
        cuts, notes = self.plan(
            begin=[m(100, 104)], end=[m(300, 302), m(380, 382)], partials={"begin": [m(250, 251, 1.0)]}
        )
        self.assertEqual(cuts, [plan.Cut(100, 302, "break")])
        self.assertRegex(notes[0], r"end at 6:20 has no begin")

    def test_begin_without_end_is_rescued_by_an_end_far_quarter(self) -> None:
        cuts, notes = self.plan(begin=[m(100, 104)], end=[], partials={"end": [m(280, 280.5, 0.95)]})
        self.assertEqual(cuts, [plan.Cut(100, 280.5, "break")])
        self.assertEqual(notes, ["end rescued at 4:40 (first quarter 0.95) for begin at 1:40"])

    def test_far_quarter_below_rescue_thresh_is_not_enough(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(913, 914, 0.5)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_far_quarters_alone_cut_nothing(self) -> None:
        cuts, notes = self.plan(begin=[], end=[], partials={"begin": [m(100, 101, 1.0)], "end": [m(280, 281, 1.0)]})
        self.assertEqual((cuts, notes), ([], []))

    def test_a_bumper_clip_opens_and_closes_breaks_in_turn(self) -> None:
        # Behind the Bastards: the same sting opens and closes every break, matching
        # a few times over within seconds
        hits = [
            m(153, 156.35, 0.85),
            m(158, 161.35, 0.99),
            m(290, 293.35, 0.99),
            m(1718, 1721.35, 0.9),
            m(1722, 1725.35, 0.99),
            m(1919, 1922.35, 0.99),
        ]
        cuts, notes = self.plan(bumper=hits)
        # each bumper is its strongest match
        self.assertEqual(cuts, [plan.Cut(158, 293.35, "break"), plan.Cut(1722, 1922.35, "break")])
        self.assertEqual(notes, [])

    def test_a_missed_bumper_resyncs_at_max_break(self) -> None:
        bumpers = [150, 1720, 1920]  # the bumper closing the first break was missed
        cuts, notes = self.plan(bumper=[m(t, t + 2) for t in bumpers])
        self.assertEqual(cuts, [plan.Cut(1720, 1922, "break")])
        self.assertRegex(notes[0], r"bumper at 2:30 to bumper at 28:40 .*longer than max_break 300 s; left in")

    def test_a_lone_bumper_is_rescued_as_either_edge(self) -> None:
        # an unpaired bumper tries the closing quarter after it, then the opening
        # quarter before it
        cuts, notes = self.plan(bumper=[m(1000, 1003)], partials={"begin": [m(800, 801, 0.9)], "end": []})
        self.assertEqual(cuts, [plan.Cut(800, 1003, "break")])
        self.assertRegex(notes[0], r"begin rescued at 13:20 .* for bumper at 16:40")

    def test_a_lone_bumper_with_no_rescue_is_left_in(self) -> None:
        cuts, notes = self.plan(bumper=[m(1000, 1003)])
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 16:40 has no partner; left in"])

    def test_a_begin_clip_alongside_a_bumper_clip_only_opens(self) -> None:
        # Galton: the first break opens with a network tag, not the sting
        cuts, notes = self.plan(begin=[m(160, 162)], bumper=[m(291, 294), m(1757, 1760), m(1964, 1967)])
        self.assertEqual(cuts, [plan.Cut(160, 294, "break"), plan.Cut(1757, 1967, "break")])
        self.assertEqual(notes, [])

    def test_a_begin_next_to_a_bumper_is_one_bumper_starting_at_the_begin(self) -> None:
        cuts, notes = self.plan(begin=[m(1755, 1757)], bumper=[m(1758, 1761), m(1964, 1967)])
        self.assertEqual(cuts, [plan.Cut(1755, 1967, "break")])
        self.assertEqual(notes, [])

    def test_an_open_break_within_max_tail_of_the_end_runs_to_the_end(self) -> None:
        cuts, notes = self.plan(bumper=[m(1000, 1003), m(1200, 1203), m(2850, 2853)])
        self.assertEqual(cuts, [plan.Cut(1000, 1203, "break"), plan.Cut(2850, 3000, "tail")])
        self.assertEqual(
            notes, ["bumper at 47:30 has no partner; cut to the end of the file, 150 s, within max_tail 200 s"]
        )

    def test_an_open_begin_within_max_tail_of_the_end_runs_to_the_end(self) -> None:
        cuts, notes = self.plan(begin=[m(2850, 2853)], end=[])
        self.assertEqual(cuts, [plan.Cut(2850, 3000, "tail")])
        self.assertRegex(notes[0], r"begin at 47:30 has no end; cut to the end of the file")

    def test_an_open_break_further_than_max_tail_from_the_end_is_left_in(self) -> None:
        cuts, notes = self.plan(bumper=[m(2700, 2703)])
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 45:00 has no partner; left in"])

    def test_an_open_break_is_not_cut_to_the_end_without_max_tail(self) -> None:
        limits: dict[str, Any] = {**self.LIMITS, "max_tail": None}
        cuts, notes = plan.plan_cuts({"bumper": [m(2850, 2853)]}, {}, 3000, **limits)
        self.assertEqual(cuts, [])
        self.assertEqual(notes, ["bumper at 47:30 has no partner; left in"])

    def test_a_missing_limit_cuts_nothing(self) -> None:
        # load_config requires each configured cue's limit; should one slip
        # through, leave the audio in
        limits: dict[str, Any] = {**self.LIMITS, "max_head": None, "max_break": None}
        cuts, _ = plan.plan_cuts(
            {"head": [m(60, 63)], "begin": [m(100, 104)], "end": [m(300, 302)]}, {"end": [m(280, 281)]}, 3000, **limits
        )
        self.assertEqual(cuts, [])

    def test_only_the_last_open_break_runs_to_the_end(self) -> None:
        # a begin replaced by a later one never runs to the end
        cuts, notes = self.plan(begin=[m(2820, 2822), m(2880, 2882)], end=[])
        self.assertEqual(cuts, [plan.Cut(2880, 3000, "tail")])
        self.assertEqual(notes[0], "begin at 47:00 has no end; left in")

    def test_a_begin_end_bumper_matching_both_clips_takes_the_stronger_role(self) -> None:
        # Money Stuff's begin and end stings differ but sound alike
        cuts, notes = self.plan(
            begin=[m(100, 104, 0.95), m(300, 304, 0.82)], end=[m(101, 103, 0.85), m(300, 302, 0.97)]
        )
        self.assertEqual(cuts, [plan.Cut(100, 302, "break")])
        self.assertEqual(
            notes,
            [
                "bumper at 1:40 matched begin 0.95 and end 0.85; taken as begin",
                "bumper at 5:00 matched begin 0.82 and end 0.97; taken as end",
            ],
        )

    def test_a_begin_cannot_close_a_break_nor_an_end_open_one(self) -> None:
        # when each takes one role, end-begin-end can only pair the last two
        cuts, notes = self.plan(begin=[m(500, 502, 0.9)], end=[m(100, 102), m(499, 501, 0.85), m(700, 702)])
        self.assertEqual(cuts, [plan.Cut(500, 702, "break")])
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
        self.assertEqual(cuts, [plan.Cut(106, 302, "break")])
        self.assertEqual(notes, [])

    def test_a_rescue_cannot_make_a_break_shorter_than_min_gap(self) -> None:
        cuts, notes = self.plan(end=[m(1089, 1091)], begin=[], partials={"begin": [m(1070, 1071, 1.0)]})
        self.assertEqual(cuts, [])
        self.assertRegex(notes[0], r"end at 18:09 has no begin")

    def test_without_a_head_the_clear_zone_runs_from_the_start_of_the_file(self) -> None:
        # Galton: no head matched, and the intro sting matched begin and end
        cuts, notes = self.plan(
            begin=[m(3, 4.7), m(9, 10.7), m(14, 15.7), m(157, 158.7)], end=[m(9, 12.35), m(291, 294.35)]
        )
        self.assertEqual(cuts, [plan.Cut(157, 294.35, "break")])
        self.assertEqual(notes, ["ignored 4 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_without_a_tail_the_clear_zone_runs_to_the_end_of_the_file(self) -> None:
        cuts, notes = self.plan(duration=1000, begin=[m(500, 502), m(985, 987)], end=[m(700, 702)])
        self.assertEqual(cuts, [plan.Cut(500, 702, "break")])
        self.assertEqual(notes, ["ignored 1 begin/end match(es) within 30 s of the head, tail or file edge"])

    def test_full_matches_below_thresh_are_ignored(self) -> None:
        cuts, notes = self.plan(
            head=[m(60, 63, 0.5)], begin=[m(100, 104, 0.5)], end=[m(280, 282, 0.5)], tail=[m(2900, 2903, 0.5)]
        )
        self.assertEqual((cuts, notes), ([], []))


class WithAdsTest(unittest.TestCase):
    def test_an_ad_is_cut_from_its_start_to_its_end(self) -> None:
        self.assertEqual(plan.with_ads([], [m(100, 120)]), [plan.Cut(100, 120, "ad")])

    def test_ads_apart_from_other_cuts_join_them_in_time_order(self) -> None:
        cuts = plan.with_ads([plan.Cut(0, 17, "head"), plan.Cut(500, 560, "break")], [m(900, 910), m(100, 120)])
        self.assertEqual(
            cuts,
            [
                plan.Cut(0, 17, "head"),
                plan.Cut(100, 120, "ad"),
                plan.Cut(500, 560, "break"),
                plan.Cut(900, 910, "ad"),
            ],
        )

    def test_an_ad_inside_a_cut_adds_nothing(self) -> None:
        cuts = [plan.Cut(500, 560, "break")]
        self.assertEqual(plan.with_ads(cuts, [m(510, 530)]), cuts)

    def test_an_ad_overlapping_or_touching_a_cut_extends_it(self) -> None:
        cuts = [plan.Cut(500, 560, "break")]
        self.assertEqual(plan.with_ads(cuts, [m(490, 510), m(560, 580)]), [plan.Cut(490, 580, "break")])

    def test_overlapping_ads_are_one_cut(self) -> None:
        # Two clips of one ad, trimmed differently.
        self.assertEqual(plan.with_ads([], [m(100, 120), m(101, 122)]), [plan.Cut(100, 122, "ad")])

    def test_audio_between_ads_stays_in(self) -> None:
        self.assertEqual(
            plan.with_ads([], [m(100, 120), m(121, 140)]), [plan.Cut(100, 120, "ad"), plan.Cut(121, 140, "ad")]
        )


class KeepSegmentsTest(unittest.TestCase):
    def test_complement_of_cuts(self) -> None:
        cuts = [plan.Cut(0, 10, "head"), plan.Cut(100, 200, "break"), plan.Cut(250, 300, "tail")]
        self.assertEqual(plan.keep_segments(cuts, 300), [(10, 100), (200, 250)])

    def test_no_cuts_keeps_everything(self) -> None:
        self.assertEqual(plan.keep_segments([], 300), [(0, 300)])


class CutPointsTest(unittest.TestCase):
    def test_join_positions_shift_by_everything_removed_before(self) -> None:
        cuts = [plan.Cut(10.0, 100.0, "break"), plan.Cut(500.0, 600.0, "break")]
        # first join at 10; second at 500 - 90 removed = 410
        self.assertEqual(plan.cut_points_in_output(cuts), [10.0, 410.0])


class FormatTimestampTest(unittest.TestCase):
    def test_formats(self) -> None:
        self.assertEqual(plan.fmt_ts(5.4), "0:05")
        self.assertEqual(plan.fmt_ts(3725.0), "1:02:05")
        self.assertEqual(plan.fmt_ts(605.0), "10:05")


if __name__ == "__main__":
    unittest.main()
