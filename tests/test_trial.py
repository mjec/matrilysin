"""Tests for trial's episode picking and preflight.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import datetime
import os
import tempfile
import unittest
from unittest import mock

from matrilysin import feed
from matrilysin import trial as c

UTC = datetime.UTC


def ep(day: int, title: str = "t", guid: str | None = None) -> feed.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return feed.Episode(
        guid=guid or f"g{day}",
        title=title,
        published=published.isoformat(),
        url=f"https://cdn.example/{day}.mp3",
    )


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


class PreflightTest(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(c.shutil, "which", return_value="/usr/bin/ffmpeg")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.workdir = tempfile.mkdtemp()

    def test_a_first_run_writes_the_example_config(self) -> None:
        with self.assertRaisesRegex(SystemExit, "config.toml"):
            c.preflight(self.workdir)
        self.assertTrue(os.path.exists(os.path.join(self.workdir, "config.toml")))

    def test_a_leftover_shows_toml_is_not_taken_for_a_first_run(self) -> None:
        with open(os.path.join(self.workdir, "shows.toml"), "w") as f:
            f.write('[bb]\nfeed = "f"\n')
        with self.assertRaisesRegex(ValueError, "shows.toml"):
            c.preflight(self.workdir)
        self.assertFalse(os.path.exists(os.path.join(self.workdir, "config.toml")))
