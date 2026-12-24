"""Tests for config.toml: loading, validation, defaults and the exclude filter.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import datetime
import os
import re
import tempfile
import unittest

from matrilysin import config, feed, match, plan

UTC = datetime.UTC


def ep(day: int, title: str = "t", guid: str | None = None) -> feed.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return feed.Episode(
        guid=guid or f"g{day}",
        title=title,
        published=published.isoformat(),
        url=f"https://cdn.example/{day}.mp3",
    )


class LoadConfigTest(unittest.TestCase):
    def write(self, text: str) -> tuple[str, str]:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "config.toml")
        with open(p, "w") as f:
            f.write(text)
        return d, p

    def test_paths_resolve_against_the_workdir_and_defaults_fill_in(self) -> None:
        d, p = self.write(
            '[shows.money-stuff]\nfeed = "https://f.example/rss"\n'
            'begin = "cues/b.wav"\nend = "cues/e.wav"\nmax_break = 240\n'
            'tail = "cues/t.wav"\nmax_tail = 180\n'
        )
        s = config.load_config(p).shows["money-stuff"]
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
        self.assertEqual(s.rescue_thresh, config.DEFAULT_RESCUE_THRESH)
        self.assertEqual(s.min_gap, config.DEFAULT_MIN_GAP)
        self.assertEqual(s.clear_zone, config.DEFAULT_CLEAR_ZONE)
        self.assertEqual(s.episodes, config.DEFAULT_EPISODES)

    def test_exclude_drops_episodes_whose_title_matches_anywhere_ignoring_case(self) -> None:
        _, p = self.write(
            '[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "could happen here|^best of"\n'
        )
        s = config.load_config(p).shows["bb"]
        eps = [
            ep(1, "Part One: Galton"),
            ep(2, "IT COULD HAPPEN HERE Weekly 212"),
            ep(3, "Best Of: Sylvia"),
            ep(4, "The best of times"),
        ]
        self.assertEqual([e.title for e in config.without_excluded(s, eps)], ["Part One: Galton", "The best of times"])

    def test_without_exclude_every_episode_stays(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = config.load_config(p).shows["bb"]
        self.assertIsNone(s.exclude)
        self.assertEqual(config.without_excluded(s, [ep(1), ep(2)]), [ep(1), ep(2)])

    def test_exclude_must_be_a_valid_regex(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nexclude = "part (one"\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*exclude 'part \(one' is not a valid regex"):
            config.load_config(p)

    def test_a_cue_needs_its_limit(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\nhead = "h.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*'head' needs 'max_head'"):
            config.load_config(p)

    def test_bumper_is_one_clip_for_both_edges_of_a_break(self) -> None:
        d, p = self.write('[shows.bb]\nfeed = "f"\nbumper = "s.wav"\nmax_break = 300\n')
        self.assertEqual(config.load_config(p).shows["bb"].cues, {"bumper": os.path.join(d, "s.wav")})

    def test_bumper_needs_max_break(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\nbumper = "s.wav"\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*'bumper' needs 'max_break'"):
            config.load_config(p)

    def test_a_bumper_clip_can_have_a_begin_or_end_clip_alongside(self) -> None:
        _, p = self.write(
            '[shows.bb]\nfeed = "f"\nbumper = "s.wav"\nbegin = "b.wav"\nmax_break = 300\nmax_tail = 420\n'
        )
        s = config.load_config(p).shows["bb"]
        self.assertEqual(set(s.cues), {"bumper", "begin"})
        self.assertEqual(s.max_tail, 420)

    def test_begin_and_end_come_together(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\nbegin = "b.wav"\nmax_break = 1\n')
        with self.assertRaisesRegex(
            ValueError, r"\[shows\.bb\].*'begin' and 'end' go together, unless there is a 'bumper'"
        ):
            config.load_config(p)

    def test_ads_is_a_directory_and_enough_without_a_cue(self) -> None:
        d, p = self.write('[shows.ct]\nfeed = "u"\nads = "cues/ct-ads"\n')
        s = config.load_config(p).shows["ct"]
        self.assertEqual((s.ads, s.cues), (os.path.join(d, "cues/ct-ads"), {}))

    def test_ads_must_be_a_path(self) -> None:
        for bad in ("3", '""', '["a.wav"]'):
            with self.subTest(bad):
                _, p = self.write(f'[shows.ct]\nfeed = "u"\nads = {bad}\n')
                with self.assertRaisesRegex(ValueError, "ads"):
                    config.load_config(p)

    def test_at_least_one_cue(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*at least one cue"):
            config.load_config(p)

    def test_missing_feed_names_the_show(self) -> None:
        _, p = self.write('[shows.bb]\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*'feed' or 'dir'"):
            config.load_config(p)

    def test_a_dir_in_place_of_a_feed_resolves_against_the_workdir(self) -> None:
        d, p = self.write('[shows.bb]\ndir = "inbox/bb"\ntail = "t.wav"\nmax_tail = 1\n')
        s = config.load_config(p).shows["bb"]
        self.assertEqual((s.feed, s.dir), (None, os.path.join(d, "inbox/bb")))
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        self.assertEqual(config.load_config(p).shows["bb"].dir, None)

    def test_a_feed_and_a_dir_are_one_too_many(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ndir = "d"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*either 'feed' or 'dir', not both"):
            config.load_config(p)

    def test_feed_and_dir_must_be_strings(self) -> None:
        for key in ("feed", "dir"):
            with self.subTest(key=key):
                _, p = self.write(f'[shows.bb]\n{key} = 3\ntail = "t.wav"\nmax_tail = 1\n')
                with self.assertRaisesRegex(ValueError, rf"\[shows\.bb\].*{key} 3 must be a string"):
                    config.load_config(p)

    def test_thresholds_must_be_between_zero_and_one(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nrescue_thresh = 1.5\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*rescue_thresh 1.5 must be above 0 and at most 1"):
            config.load_config(p)

    def test_without_keep_everything_is_kept_and_a_first_run_starts_small(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = config.load_config(p).shows["bb"]
        self.assertIsNone(s.keep)
        self.assertEqual(s.start, config.DEFAULT_START)

    def test_start_defaults_to_keep(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nkeep = 10\n')
        s = config.load_config(p).shows["bb"]
        self.assertEqual((s.keep, s.start), (10, 10))

    def test_start_can_be_set(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nkeep = 10\nstart = 2\n')
        s = config.load_config(p).shows["bb"]
        self.assertEqual((s.keep, s.start), (10, 2))

    def test_keep_and_start_must_be_positive_whole_numbers(self) -> None:
        for line in ("keep = 0", "start = -1", "keep = 2.5", 'start = "3"', "keep = true"):
            with self.subTest(line):
                _, p = self.write(f'[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n{line}\n')
                with self.assertRaisesRegex(
                    ValueError, r"\[shows\.bb\]: (keep|start) .* must be a whole number above 0"
                ):
                    config.load_config(p)

    def test_unknown_key_is_an_error(self) -> None:
        _, p = self.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nthreshold = 0.5\n')
        with self.assertRaisesRegex(ValueError, r"\[shows\.bb\].*'threshold'"):
            config.load_config(p)

    def test_show_names_must_be_safe_directory_names(self) -> None:
        _, p = self.write('[shows."../evil"]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, "show name"):
            config.load_config(p)

    def test_defaults_fill_in_and_a_show_overrides_them(self) -> None:
        _, p = self.write(
            "[defaults]\nthresh = 0.7\nmin_gap = 20\nmax_tail = 60\n"
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\nthresh = 0.9\n'
            '[shows.b]\nfeed = "f"\ntail = "t.wav"\n'
        )
        loaded = config.load_config(p).shows
        self.assertEqual((loaded["a"].thresh, loaded["a"].min_gap, loaded["a"].max_tail), (0.9, 20, 60))
        self.assertEqual((loaded["b"].thresh, loaded["b"].min_gap), (0.7, 20))

    def test_merge_gap_defaults_to_the_planners_and_can_be_set(self) -> None:
        _, p = self.write(
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n'
            '[shows.b]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nmerge_gap = 8\n'
        )
        loaded = config.load_config(p).shows
        self.assertEqual((loaded["a"].merge_gap, loaded["b"].merge_gap), (plan.MERGE_GAP, 8))

    def test_merge_gap_must_be_under_min_gap(self) -> None:
        # Matches closer than min_gap are dropped as crowded, which leaves the
        # audio in; merging them instead makes one bumper that can cut.
        for line, why in (("merge_gap = -1", "at least 0"), ("merge_gap = 30", "less than min_gap 30")):
            with self.subTest(line):
                _, p = self.write(f"[defaults]\n{line}\n")
                with self.assertRaisesRegex(ValueError, rf"\[defaults\]: merge_gap .* must be {why}"):
                    config.load_config(p)

    def test_a_bad_default_names_defaults(self) -> None:
        _, p = self.write('[defaults]\nthresh = 1.5\n[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"\[defaults\]: thresh 1.5 must be above 0"):
            config.load_config(p)

    def test_defaults_hold_only_what_shows_share(self) -> None:
        # A feed or a cue clip belongs to one show.
        for key in ("feed", "tail", "feed_image", "threshold"):
            with self.subTest(key):
                _, p = self.write(f'[defaults]\n{key} = "x"\n')
                with self.assertRaisesRegex(ValueError, rf"\[defaults\].*'{key}'"):
                    config.load_config(p)

    def test_unknown_tables_are_an_error_and_a_bare_show_says_where_it_goes(self) -> None:
        _, p = self.write('[bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with self.assertRaisesRegex(ValueError, r"'bb'.*\[shows\.bb\]"):
            config.load_config(p)

    def test_the_feeds_text_is_left_alone_unless_set(self) -> None:
        _, p = self.write(
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n'
            '[shows.b]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nfeed_title = "%s!"\nfeed_author = "Me"\n'
        )
        loaded = config.load_config(p).shows
        self.assertEqual((loaded["a"].feed_title, loaded["a"].feed_author), (None, None))
        self.assertEqual((loaded["b"].feed_title, loaded["b"].feed_author), ("%s!", "Me"))

    def test_a_show_can_opt_out_of_defaults_text(self) -> None:
        _, p = self.write(
            '[defaults]\nfeed_title = "%s via matrilysin"\n'
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nfeed_title = "%s"\n'
        )
        self.assertEqual(config.load_config(p).shows["a"].feed_title, "%s")

    def test_the_feeds_text_must_be_text_xml_can_hold(self) -> None:
        for key in ("feed_title", "feed_author"):
            for value in ("3", '" "', r'"\u0007"'):
                with self.subTest(key=key, value=value):
                    _, p = self.write(f"[defaults]\n{key} = {value}\n")
                    with self.assertRaisesRegex(ValueError, rf"\[defaults\]: {key} .* must be text"):
                        config.load_config(p)

    def test_the_cover_is_left_alone_unless_set(self) -> None:
        _, p = self.write('[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        s = config.load_config(p).shows["a"]
        self.assertEqual((s.feed_image, s.feed_overlay), (None, None))

    def test_cover_images_resolve_against_the_workdir(self) -> None:
        d, p = self.write(
            '[defaults]\nfeed_overlay = "badge.png"\n'
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nfeed_image = "art/a.png"\n'
        )
        s = config.load_config(p).shows["a"]
        self.assertEqual((s.feed_image, s.feed_overlay), (os.path.join(d, "art/a.png"), os.path.join(d, "badge.png")))

    def test_an_overlay_can_be_none_or_the_built_in_one(self) -> None:
        d, p = self.write(
            '[defaults]\nfeed_overlay = "matrilysin"\nmax_tail = 1\n'
            '[shows.a]\nfeed = "f"\ntail = "t.wav"\n'
            '[shows.b]\nfeed = "f"\ntail = "t.wav"\nfeed_overlay = "none"\n'
            '[shows.c]\nfeed = "f"\ntail = "t.wav"\nfeed_overlay = "./none"\n'
        )
        loaded = config.load_config(p).shows
        self.assertEqual(loaded["a"].feed_overlay, config.OVERLAYS["matrilysin"])
        self.assertTrue(os.path.isfile(config.OVERLAYS["matrilysin"]))
        self.assertIsNone(loaded["b"].feed_overlay)
        self.assertEqual(loaded["c"].feed_overlay, os.path.join(d, "./none"))
        # Ours is drawn to be seen on any cover; yours is as you made it.
        self.assertEqual([loaded[s].overlay_backdrop for s in "abc"], [True, False, False])

    def test_cover_images_must_be_paths(self) -> None:
        show = '[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n'
        for text in ("[defaults]\nfeed_overlay = true\n", show + 'feed_overlay = ""\n', show + "feed_image = 3\n"):
            with self.subTest(text):
                _, p = self.write(text)
                with self.assertRaisesRegex(ValueError, r"feed_(overlay|image) .* must be a path"):
                    config.load_config(p)

    def test_no_shows_is_fine(self) -> None:
        _, p = self.write("[defaults]\nthresh = 0.8\n")
        self.assertEqual(config.load_config(p).shows, {})

    def test_the_example_loads(self) -> None:
        _, p = self.write(config.CONFIG_TOML_EXAMPLE)
        self.assertEqual(list(config.load_config(p).shows), ["money-stuff"])


class FetchLimitsTest(unittest.TestCase):
    def load(self, text: str) -> config.Config:
        p = os.path.join(tempfile.mkdtemp(), "config.toml")
        with open(p, "w") as f:
            f.write(text)
        return config.load_config(p)

    def test_without_fetch_the_limits_are_the_defaults(self) -> None:
        limits = self.load("").limits
        self.assertEqual(limits, config.Limits())
        self.assertEqual(
            (limits.max_episode_s, limits.max_episode_bytes, limits.download_deadline_s), (6 * 3600, 1024**3, 30 * 60)
        )

    def test_fetch_sets_them_in_hours_mb_and_minutes(self) -> None:
        limits = self.load("[fetch]\nmax_episode_hours = 8\nmax_episode_mb = 2048\ndownload_minutes = 45\n").limits
        self.assertEqual(
            (limits.max_episode_s, limits.max_episode_bytes, limits.download_deadline_s),
            (8 * 3600, 2048 * 1024**2, 2700),
        )

    def test_the_decode_timeout_follows_the_episode_cap(self) -> None:
        # Raise the cap, and longer episodes need longer to decode.
        self.assertEqual(config.Limits().decode_timeout_s, 15 * 60)
        self.assertEqual(self.load("[fetch]\nmax_episode_hours = 12\n").limits.decode_timeout_s, 30 * 60)

    def test_limits_must_be_positive_numbers(self) -> None:
        for line in (
            "max_episode_hours = 0",
            "max_episode_mb = -1",
            'download_minutes = "30"',
            "max_episode_hours = true",
        ):
            with self.subTest(line), self.assertRaisesRegex(ValueError, r"\[fetch\]: .* must be a number above 0"):
                self.load(f"[fetch]\n{line}\n")

    def test_an_unknown_fetch_key_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, r"\[fetch\].*'max_episode_s'"):
            self.load("[fetch]\nmax_episode_s = 100\n")


class FindConfigTest(unittest.TestCase):
    def test_config_toml_in_the_workdir(self) -> None:
        d = tempfile.mkdtemp()
        self.assertEqual(config.find_config(d), os.path.join(d, "config.toml"))

    def test_a_leftover_shows_toml_says_how_to_move(self) -> None:
        d = tempfile.mkdtemp()
        with open(os.path.join(d, "shows.toml"), "w") as f:
            f.write('[bb]\nfeed = "f"\n')
        with self.assertRaisesRegex(ValueError, r"shows\.toml.*config\.toml.*\[shows\.NAME\]"):
            config.find_config(d)
        with open(os.path.join(d, "config.toml"), "w") as f:
            f.write("")
        self.assertEqual(config.find_config(d), os.path.join(d, "config.toml"))


DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs", "config.md")


class DocsTest(unittest.TestCase):
    """docs/config.md stays in step with config.py: it documents every setting
    and no other, with the defaults the code uses, and its example is the one
    trial writes."""

    def setUp(self) -> None:
        with open(DOCS, encoding="utf-8") as f:
            self.doc = f.read()
        # A settings table's rows: | `key` | default | meaning |
        self.rows = {
            m[1]: m[2].strip() for m in re.finditer(r"^\|\s*`([a-z_]+)`\s*\|([^|]*)\|", self.doc, flags=re.MULTILINE)
        }

    def test_the_example_is_the_one_trial_writes(self) -> None:
        blocks = re.findall(r"^```toml\n(.*?)^```$", self.doc, flags=re.MULTILINE | re.DOTALL)
        self.assertIn(config.CONFIG_TOML_EXAMPLE, blocks)

    def test_every_setting_is_documented_and_no_other(self) -> None:
        self.assertEqual(set(self.rows), config.SHOW_KEYS | set(config.FETCH_KEYS))

    def test_the_documented_defaults_are_the_codes(self) -> None:
        limits = config.Limits()
        defaults: dict[str, float] = {
            "thresh": match.DEFAULT_THRESH,
            "rescue_thresh": config.DEFAULT_RESCUE_THRESH,
            "clear_zone": config.DEFAULT_CLEAR_ZONE,
            "min_gap": config.DEFAULT_MIN_GAP,
            "merge_gap": plan.MERGE_GAP,
            "episodes": config.DEFAULT_EPISODES,
            "max_episode_hours": limits.max_episode_s / 3600,
            "max_episode_mb": limits.max_episode_bytes / 1024**2,
            "download_minutes": limits.download_deadline_s / 60,
        }
        for key, value in defaults.items():
            with self.subTest(key=key):
                self.assertEqual(self.rows[key], f"{value:g}")


if __name__ == "__main__":
    unittest.main()
