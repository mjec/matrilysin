"""Tests for trial's episode picking and preflight.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import datetime
import os
import tempfile
import unittest
from unittest import mock

from matrilysin import audio, feed, plan
from matrilysin import trial as c
from matrilysin.config import Show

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


class StepRunTest(unittest.TestCase):
    def test_every_ffmpeg_call_is_confined_to_episode_formats(self) -> None:
        # The episode is the feed's, so untrusted: ffmpeg may read it only as
        # one of the formats an episode can be, as fetch does.
        show = Show("bb", "https://feed.example/bb", {}, None, None, None, 0.5, 0.4, 1.0, 1.0, 3)
        found = mock.Mock(
            duration=100.0,
            matches={},
            partials={},
            best_miss={},
            cuts=[plan.Cut(10.0, 20.0, "break")],
            notes=[],
        )
        with tempfile.TemporaryDirectory() as workdir:
            paths = c.Paths(workdir, show)
            with (
                mock.patch.object(c, "load_needles"),
                mock.patch.object(c, "find_breaks", return_value=found),
                mock.patch.object(c, "decode") as decode,
                mock.patch.object(c, "write_cut") as write_cut,
                mock.patch.object(c, "write_snippet") as write_snippet,
                mock.patch.object(c, "say"),
            ):
                c.step_run(show, paths, [ep(1)], rerun=False)
        for call in (decode, write_cut, write_snippet):
            with self.subTest(call._mock_name):
                call.assert_called_once()
                self.assertEqual(call.call_args.kwargs["formats"], audio.EPISODE_FORMATS)


class DirShowTest(unittest.TestCase):
    def test_picks_from_its_dir_and_copies_the_pick_in(self) -> None:
        inbox = tempfile.mkdtemp()
        for day in range(4):
            path = os.path.join(inbox, f"{day}.mp3")
            with open(path, "w") as f:
                f.write(str(day))
            t = (datetime.datetime.now(UTC) - datetime.timedelta(days=10 - day)).timestamp()
            os.utime(path, (t, t))
        show = Show("bb", None, {}, None, None, None, 0.5, 0.4, 1.0, 1.0, 2, dir=inbox)
        with (
            tempfile.TemporaryDirectory() as workdir,
            mock.patch.object(c, "fetch_feed") as fetch_feed,
            mock.patch.object(c, "download") as download,
            mock.patch.object(c, "say"),
        ):
            paths = c.Paths(workdir, show)
            os.makedirs(paths.root)
            picked = c.step_select(show, paths)
            c.step_download(show, paths, picked)
            self.assertEqual([e.guid for e in picked], ["3.mp3", "0.mp3"])
            with open(paths.episode(picked[0])) as f:
                self.assertEqual(f.read(), "3")
        fetch_feed.assert_not_called()
        download.assert_not_called()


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
