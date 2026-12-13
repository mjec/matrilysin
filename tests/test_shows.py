"""Tests for shows.toml: loading, validation and the exclude filter.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import datetime
import os
import tempfile
import unittest

from matrilysin import feed, match, shows

UTC = datetime.UTC


def ep(day: int, title: str = "t", guid: str | None = None) -> feed.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return feed.Episode(
        guid=guid or f"g{day}",
        title=title,
        published=published.isoformat(),
        url=f"https://cdn.example/{day}.mp3",
    )


class LoadShowsTest(unittest.TestCase):
    def write(self, text: str) -> tuple[str, str]:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "shows.toml")
        with open(p, "w") as f:
            f.write(text)
        return d, p

    def test_paths_resolve_against_the_workdir_and_defaults_fill_in(self) -> None:
        d, p = self.write(
            '[money-stuff]\nfeed = "https://f.example/rss"\n'
            'begin = "cues/b.wav"\nend = "cues/e.wav"\nmax_break = 240\n'
            'tail = "cues/t.wav"\nmax_tail = 180\n'
        )
        s = shows.load_shows(p)["money-stuff"]
        self.assertEqual(
            s.cues,
            {
                "begin": os.path.join(d, "cues/b.wav"),
                "end": os.path.join(d, "cues/e.wav"),
                "tail": os.path.join(d, "cues/t.wav"),
            },
        )
        self.assertEqual((s.max_head, s.max_break, s.max_tail), (None, 240, 180))
        self.assertEqual(s.thresh, match.DEFAULT_THRESH)
        self.assertEqual(s.rescue_thresh, shows.DEFAULT_RESCUE_THRESH)
        self.assertEqual(s.min_gap, shows.DEFAULT_MIN_GAP)
        self.assertEqual(s.clear_zone, shows.DEFAULT_CLEAR_ZONE)
        self.assertEqual(s.episodes, shows.DEFAULT_EPISODES)

    def test_exclude_drops_episodes_whose_title_matches_anywhere_ignoring_case(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "could happen here|^best of"\n')
        s = shows.load_shows(p)["bb"]
        eps = [
            ep(1, "Part One: Galton"),
            ep(2, "IT COULD HAPPEN HERE Weekly 212"),
            ep(3, "Best Of: Sylvia"),
            ep(4, "The best of times"),
        ]
        self.assertEqual([e.title for e in shows.without_excluded(s, eps)], ["Part One: Galton", "The best of times"])

    def test_without_exclude_every_episode_stays(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = shows.load_shows(p)["bb"]
        self.assertIsNone(s.exclude)
        self.assertEqual(shows.without_excluded(s, [ep(1), ep(2)]), [ep(1), ep(2)])

    def test_exclude_must_be_a_valid_regex(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "part (one"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*exclude 'part \(one' is not a valid regex"):
            shows.load_shows(p)

    def test_a_cue_needs_its_limit(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nhead = "h.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'head' needs 'max_head'"):
            shows.load_shows(p)

    def test_bumper_is_one_clip_for_both_edges_of_a_break(self) -> None:
        d, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\nmax_break = 300\n')
        self.assertEqual(shows.load_shows(p)["bb"].cues, {"bumper": os.path.join(d, "s.wav")})

    def test_bumper_needs_max_break(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'bumper' needs 'max_break'"):
            shows.load_shows(p)

    def test_a_bumper_clip_can_have_a_begin_or_end_clip_alongside(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbumper = "s.wav"\nbegin = "b.wav"\nmax_break = 300\nmax_tail = 420\n')
        s = shows.load_shows(p)["bb"]
        self.assertEqual(set(s.cues), {"bumper", "begin"})
        self.assertEqual(s.max_tail, 420)

    def test_begin_and_end_come_together(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\nbegin = "b.wav"\nmax_break = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'begin' and 'end' go together, unless there is a 'bumper'"):
            shows.load_shows(p)

    def test_at_least_one_cue(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*at least one cue"):
            shows.load_shows(p)

    def test_missing_feed_names_the_show(self) -> None:
        _, p = self.write('[bb]\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'feed'"):
            shows.load_shows(p)

    def test_thresholds_must_be_between_zero_and_one(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nrescue_thresh = 1.5\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*rescue_thresh 1.5 must be above 0 and at most 1"):
            shows.load_shows(p)

    def test_without_keep_everything_is_kept_and_a_first_run_starts_small(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = shows.load_shows(p)["bb"]
        self.assertIsNone(s.keep)
        self.assertEqual(s.start, shows.DEFAULT_START)

    def test_start_defaults_to_keep(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nkeep = 10\n')
        s = shows.load_shows(p)["bb"]
        self.assertEqual((s.keep, s.start), (10, 10))

    def test_start_can_be_set(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nkeep = 10\nstart = 2\n')
        s = shows.load_shows(p)["bb"]
        self.assertEqual((s.keep, s.start), (10, 2))

    def test_keep_and_start_must_be_positive_whole_numbers(self) -> None:
        for line in ("keep = 0", "start = -1", "keep = 2.5", 'start = "3"', "keep = true"):
            with self.subTest(line):
                _, p = self.write(f'[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n{line}\n')
                with self.assertRaisesRegex(ValueError, r"\[bb\]: (keep|start) .* must be a whole number above 0"):
                    shows.load_shows(p)

    def test_unknown_key_is_an_error(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nthreshold = 0.5\n')
        with self.assertRaisesRegex(ValueError, r"\[bb\].*'threshold'"):
            shows.load_shows(p)

    def test_show_names_must_be_safe_directory_names(self) -> None:
        _, p = self.write('["../evil"]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, "show name"):
            shows.load_shows(p)


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
