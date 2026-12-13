"""Tests for trial's feed parsing, episode picking and config.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""
import datetime
import os
import tempfile
import unittest

from matrilysin import match
from matrilysin import trial as c

UTC = datetime.UTC


def ep(day: int, title: str = "t", guid: str | None = None) -> c.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return c.Episode(
        guid=guid or f"g{day}",
        title=title,
        published=published.isoformat(),
        url=f"https://cdn.example/{day}.mp3",
    )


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
        self.assertEqual(s.thresh, match.DEFAULT_THRESH)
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
