"""Tests for matrilysin fetch: choosing what to cut, pruning, and one show's pass
with the network, ffmpeg and the matcher patched out.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import contextlib
import dataclasses
import datetime
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from typing import Any, cast
from unittest import mock
from xml.etree import ElementTree

import numpy as np

from matrilysin import audio, breaks, config, cover, feed, fetch, net
from matrilysin.plan import Cut

UTC = datetime.UTC


def ep(day: int, title: str = "t") -> feed.Episode:
    published = datetime.datetime(2026, 1, 1, tzinfo=UTC) + datetime.timedelta(days=day)
    return feed.Episode(
        guid=f"g{day}", title=title, published=published.isoformat(), url=f"https://cdn.example/{day}.mp3"
    )


def show(**changes: Any) -> config.Show:
    base = config.Show(
        name="bb",
        feed="https://upstream.example/rss",
        cues={"tail": "t.wav"},
        max_head=None,
        max_break=None,
        max_tail=60,
        thresh=0.8,
        rescue_thresh=0.8,
        clear_zone=30,
        min_gap=30,
        episodes=5,
        exclude=re.compile("trailer", re.IGNORECASE),
        start=2,
    )
    return dataclasses.replace(base, **changes)


def entry(e: feed.Episode, status: str = "served", **extra: Any) -> fetch.Entry:
    """An entry with only the fields a test needs, hence the cast."""
    return cast(fetch.Entry, {"status": status, "episode": fetch.record(e), **extra})


# state.json as the tests read it back: JSON, unchecked.
SavedState = dict[str, dict[str, Any]]


class LogTest(unittest.TestCase):
    def logged(self, **fields: object) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            fetch.log("served", **fields)
        return out.getvalue()

    def test_one_json_object_per_line(self) -> None:
        self.assertEqual(self.logged(show="bb", cuts=2), '{"event":"served","show":"bb","cuts":2}\n')

    def test_long_fields_are_cut_short_so_the_line_fits(self) -> None:
        # guids and ffmpeg's errors come from upstream, at any length; syslog
        # cuts long lines, and a cut line is no longer JSON.
        for guid, error in (("g" * 5000, "e" * 5000), ("\u00e9" * 3000, "x"), ("short", "\u2603" * 900)):
            with self.subTest(guid=guid[:3], error=error[:3]):
                line = self.logged(show="bb", guid=guid, error=error, cuts=3)
                self.assertLessEqual(len(line.encode()), fetch.MAX_LOG_LINE)
                entry = json.loads(line)
                self.assertEqual((entry["show"], entry["cuts"]), ("bb", 3))
                for key, value in (("guid", guid), ("error", error)):
                    got: str = entry[key]
                    self.assertTrue(got == value or (got.endswith("\u2026") and value.startswith(got[:-1])), key)


class SelectTest(unittest.TestCase):
    def test_a_first_run_cuts_the_newest_start_and_skips_the_rest(self) -> None:
        eps = [ep(5), ep(4), ep(3, "Trailer"), ep(2), ep(1)]
        todo, marks = fetch.select(show(), {}, eps)
        self.assertEqual([e.guid for e in todo], ["g5", "g4"])
        self.assertEqual(marks, {"g3": "excluded", "g2": "skipped", "g1": "skipped"})

    def test_later_runs_cut_every_episode_not_seen_before(self) -> None:
        state = {"g2": entry(ep(2)), "g1": entry(ep(1), "skipped")}
        eps = [ep(6), ep(5), ep(4), ep(3, "trailer"), ep(2), ep(1)]
        todo, marks = fetch.select(show(), state, eps)
        self.assertEqual([e.guid for e in todo], ["g6", "g5", "g4"])
        self.assertEqual(marks, {"g3": "excluded"})

    def test_a_changed_filter_does_not_revisit_or_unpublish(self) -> None:
        state = {"g2": entry(ep(2, "Trailer")), "g1": entry(ep(1, "Bonus"), "excluded")}
        todo, marks = fetch.select(show(), state, [ep(2, "Trailer"), ep(1, "Bonus")])
        self.assertEqual((todo, marks), ([], {}))

    def test_a_failing_download_is_tried_again(self) -> None:
        state = {"g2": entry(ep(2)), "g1": entry(ep(1), "failing")}
        todo, marks = fetch.select(show(), state, [ep(3), ep(2), ep(1)])
        self.assertEqual(([e.guid for e in todo], marks), (["g3", "g1"], {}))


class DownloadFailedTest(unittest.TestCase):
    NOW = datetime.datetime(2026, 12, 13, 12, tzinfo=datetime.UTC)

    def test_a_first_failure_is_failing_since_now(self) -> None:
        e = fetch.download_failed(None, ep(1), "connection reset", self.NOW)
        self.assertEqual(
            e,
            {
                "status": "failing",
                "episode": entry(ep(1))["episode"],
                "since": self.NOW.isoformat(),
                "error": "connection reset",
            },
        )

    def test_a_later_failure_keeps_the_first_time_and_the_latest_error(self) -> None:
        first = fetch.download_failed(None, ep(1), "connection reset", self.NOW)
        later = fetch.download_failed(first, ep(1), "HTTP Error 503", self.NOW + datetime.timedelta(days=6))
        self.assertEqual(later, {**first, "error": "HTTP Error 503"})

    def test_failing_past_the_limit_is_rejected(self) -> None:
        # A download that trickles to the deadline holds every pass up for 30
        # minutes, so it can't be tried for ever.
        first = fetch.download_failed(None, ep(1), "connection reset", self.NOW)
        later = fetch.download_failed(first, ep(1), "HTTP Error 404", self.NOW + fetch.GIVE_UP_AFTER)
        self.assertEqual(later["status"], "rejected")
        self.assertEqual(later["error"], "failing since 2026-12-13T12:00:00+00:00, giving up: HTTP Error 404")


class PruneTest(unittest.TestCase):
    def test_serves_the_newest_keep_and_prunes_older(self) -> None:
        state = {
            "g4": entry(ep(4)),
            "g3": entry(ep(3)),
            "g2": entry(ep(2), "skipped"),
            "g1": entry(ep(1)),
            "g0": entry(ep(0)),
        }
        self.assertEqual(sorted(fetch.to_prune(show(keep=2), state)), ["g0", "g1"])

    def test_without_keep_nothing_is_pruned(self) -> None:
        self.assertEqual(fetch.to_prune(show(), {f"g{d}": entry(ep(d)) for d in range(50)}), [])


class ServedTest(unittest.TestCase):
    def test_served_entries_under_the_base_url(self) -> None:
        state = {
            "g1": entry(ep(1), file="a b.mp3", length=10, duration=60.0),
            "g2": entry(ep(2), "pruned", file="old.mp3", length=1, duration=1.0),
        }
        self.assertEqual(
            fetch.served(state, "https://ours.example/feeds/", "bb"),
            {"g1": feed.Served(url="https://ours.example/feeds/bb/a%20b.mp3", length=10, duration=60.0)},
        )


def upstream(*eps: feed.Episode) -> bytes:
    items = "".join(
        f"<item><title>{e.title}</title><guid>{e.guid}</guid>"
        f"<pubDate>{datetime.datetime.fromisoformat(e.published):%a, %d %b %Y %H:%M:%S +0000}</pubDate>"
        f'<enclosure url="{e.url}" length="1" type="audio/mpeg"/></item>'
        for e in eps
    )
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>BB</title>{items}</channel></rss>'.encode()


class RunShowCase(unittest.TestCase):
    """One pass over a show with fakes for everything outside this repo: each
    "download" writes the episode's URL, ffprobe finds g2 isn't audio, and the
    "matcher" cuts 10 s to 40 s out of g3 and finds nothing in g1."""

    NOT_AUDIO = 2  # the day of the episode the probe rejects
    HAS_A_BREAK = 3  # and of the one with a break

    def setUp(self) -> None:
        self.workdir = tempfile.mkdtemp()
        self.out = tempfile.mkdtemp()
        self.feed_xml = upstream(ep(3), ep(2), ep(1))
        self.downloads: list[str] = []
        self.unreachable = {"https://cdn.example/0.mp3"}
        self.limits = config.Limits()
        patches = {
            "fetch_feed": mock.Mock(side_effect=self.fake_fetch_feed),
            "download": mock.Mock(side_effect=self.fake_download),
            "load_needles": mock.Mock(return_value=breaks.Needles({}, {})),
            "check_audio": mock.Mock(side_effect=self.fake_check_audio),
            "decode": mock.Mock(side_effect=self.fake_decode),
            "find_breaks": mock.Mock(side_effect=self.fake_find_breaks),
            "write_cut": mock.Mock(side_effect=self.fake_write_cut),
            "log": mock.Mock(),
        }
        for name, fake in patches.items():
            patcher = mock.patch.object(fetch, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def fake_fetch_feed(self, _url: str) -> bytes:
        return self.feed_xml

    def fake_download(self, url: str, dest: str, **_limits: float) -> None:
        if url in self.unreachable:
            raise net.DownloadError("connection reset")
        self.downloads.append(url)
        with open(dest, "wb") as f:
            f.write(url.encode())

    @staticmethod
    def day_of(path: str) -> int:
        with open(path, "rb") as f:
            return int(f.read().decode().rsplit("/", 1)[1].removesuffix(".mp3"))

    def fake_check_audio(self, path: str) -> None:
        if self.day_of(path) == self.NOT_AUDIO:
            raise audio.NotAudioError("ffprobe: html, not an episode's container")

    def fake_decode(self, path: str, **_: object) -> np.ndarray[Any, np.dtype[np.int16]]:
        """100 s of samples, each the episode's day."""
        return np.full(100 * 8000, self.day_of(path), np.int16)

    def fake_find_breaks(self, hay: Any, _needles: Any, _show: Any) -> breaks.Breaks:
        cuts = [Cut(10, 40, "break")] if hay[0] == self.HAS_A_BREAK else []
        return breaks.Breaks(duration=100, matches={}, partials={}, best_miss={}, cuts=cuts, notes=[])

    def fake_write_cut(self, src: str, dest: str, keep: list[tuple[float, float]], **_: object) -> None:
        with open(src, "rb") as f, open(dest, "wb") as g:
            g.write(b"cut " + repr(keep).encode() + b" of " + f.read())

    def run_show(self, s: config.Show | None = None) -> SavedState:
        fetch.run_show(s or show(start=3), self.workdir, self.out, "https://ours.example/", self.limits)
        with open(os.path.join(self.workdir, "fetch", "bb", "state.json")) as f:
            return json.load(f)["episodes"]

    def served_feed(self) -> list[tuple[str | None, str | None]]:
        channel = ElementTree.parse(os.path.join(self.out, "bb", "feed.xml")).getroot().find("channel")
        assert channel is not None
        return [
            (i.findtext("guid"), e.get("url"))
            for i in channel.findall("item")
            if (e := i.find("enclosure")) is not None
        ]

    def read_served(self, state: SavedState, guid: str) -> bytes:
        with open(os.path.join(self.out, "bb", state[guid]["file"]), "rb") as f:
            return f.read()


class RunShowTest(RunShowCase):
    def test_cuts_rejects_what_is_not_audio_and_writes_the_feed(self) -> None:
        state = self.run_show()

        self.assertEqual({g: e["status"] for g, e in state.items()}, {"g3": "served", "g2": "rejected", "g1": "served"})
        self.assertEqual(self.read_served(state, "g3"), b"cut [(0.0, 10), (40, 100)] of https://cdn.example/3.mp3")
        self.assertEqual((state["g3"]["duration"], state["g3"]["cuts"]), (70, [[10, 40]]))
        self.assertEqual(state["g2"]["error"], "ffprobe: html, not an episode's container")
        self.assertEqual(self.read_served(state, "g1"), b"https://cdn.example/1.mp3")
        self.assertEqual((state["g1"]["duration"], state["g1"]["cuts"]), (100, []))
        self.assertEqual(state["g3"]["length"], len(self.read_served(state, "g3")))
        self.assertEqual(
            self.served_feed(),
            [(g, f"https://ours.example/bb/{state[g]['file']}") for g in ("g3", "g1")],
        )
        # Not audio, so never served: it could be a local file or a web page.
        self.assertEqual(
            sorted(os.listdir(os.path.join(self.out, "bb"))),
            sorted(["feed.xml", *(state[g]["file"] for g in ("g3", "g1"))]),
        )
        self.assertEqual(os.listdir(os.path.join(self.workdir, "fetch", "bb", "downloads")), [])

    def test_the_served_feed_is_relabelled_as_the_show_says(self) -> None:
        self.run_show(show(start=3, feed_title="%s via matrilysin", feed_author="Me"))
        channel = ElementTree.parse(os.path.join(self.out, "bb", "feed.xml")).getroot().find("channel")
        assert channel is not None
        self.assertEqual(channel.findtext("title"), "BB via matrilysin")
        self.assertEqual(channel.findtext(f"{{{feed.ITUNES}}}author"), "Me")

    def test_serves_uncut_when_cutting_fails(self) -> None:
        fetch.write_cut.side_effect = RuntimeError("cutting: ffmpeg failed")  # type: ignore[attr-defined]
        state = self.run_show()
        self.assertEqual(state["g3"]["status"], "served")
        self.assertEqual(self.read_served(state, "g3"), b"https://cdn.example/3.mp3")
        self.assertEqual((state["g3"]["duration"], state["g3"]["error"]), (None, "cutting: ffmpeg failed"))
        self.assertIn("g3", [g for g, _ in self.served_feed()])

    def test_a_second_run_cuts_only_what_is_new(self) -> None:
        self.run_show()
        self.downloads.clear()
        self.feed_xml = upstream(ep(4), ep(3), ep(2), ep(1))
        state = self.run_show()
        self.assertEqual(self.downloads, ["https://cdn.example/4.mp3"])
        self.assertEqual(state["g4"]["status"], "served")

    def test_a_failed_download_is_tried_again_next_run(self) -> None:
        self.feed_xml = upstream(ep(1), ep(0))
        state = self.run_show()
        self.assertEqual((state["g0"]["status"], state["g0"]["error"]), ("failing", "connection reset"))
        self.assertEqual([g for g, _ in self.served_feed()], ["g1"])
        self.unreachable.clear()
        state = self.run_show()
        self.assertEqual(state["g0"]["status"], "served")
        self.assertEqual([g for g, _ in self.served_feed()], ["g1", "g0"])

    def test_pruning_deletes_the_file_and_drops_it_from_the_feed(self) -> None:
        state = self.run_show()
        g1_file = os.path.join(self.out, "bb", state["g1"]["file"])
        self.feed_xml = upstream(ep(4), ep(3), ep(2), ep(1))
        state = self.run_show(show(start=3, keep=2))  # g2 was rejected, so g4, g3 and g1 are served
        self.assertEqual(state["g1"]["status"], "pruned")
        self.assertFalse(os.path.exists(g1_file))
        self.assertEqual([g for g, _ in self.served_feed()], ["g4", "g3"])

    def test_an_episode_with_a_bad_date_is_not_pruned_as_it_is_cut(self) -> None:
        bad = b"<item><guid>g9</guid><pubDate>whenever</pubDate><enclosure url='https://cdn.example/9.mp3'/></item>"
        self.feed_xml = upstream(ep(3), ep(1)).replace(b"</channel>", bad + b"</channel>")
        state = self.run_show(show(start=3, keep=2))
        self.assertEqual(state["g9"]["status"], "served")
        self.assertEqual(state["g1"]["status"], "pruned")
        self.assertEqual([g for g, _ in self.served_feed()], ["g3", "g9"])

    def test_an_episode_upstream_drops_stays_served(self) -> None:
        self.run_show()
        self.feed_xml = upstream(ep(4), ep(3), ep(2))
        state = self.run_show()
        self.assertEqual(state["g1"]["status"], "served")
        self.assertEqual([g for g, _ in self.served_feed()], ["g4", "g3", "g1"])

    def test_serves_uncut_when_matching_raises(self) -> None:
        # A bug the episode trips is that episode's problem: it mustn't stop
        # the rest of the show, run after run.
        fetch.find_breaks.side_effect = ValueError("bad shape")  # type: ignore[attr-defined]
        state = self.run_show()
        self.assertEqual({g: e["status"] for g, e in state.items()}, {"g3": "served", "g2": "rejected", "g1": "served"})
        self.assertEqual(self.read_served(state, "g3"), b"https://cdn.example/3.mp3")
        self.assertEqual(state["g3"]["error"], "ValueError: bad shape")
        self.assertEqual([g for g, _ in self.served_feed()], ["g3", "g1"])

    def test_serves_uncut_when_decoding_audio_fails(self) -> None:
        # Past the probe it's audio: a failure from here on may be passing (the
        # box short of memory), and must not lose the episode for good.
        for err, text in (
            (MemoryError(), "MemoryError: "),
            (
                audio.TooLongError("decode: x.mp3 runs to the 21600 s cap"),
                "TooLongError: decode: x.mp3 runs to the 21600 s cap",
            ),
            (
                subprocess.TimeoutExpired(["ffmpeg"], 900),
                "TimeoutExpired: Command '['ffmpeg']' timed out after 900 seconds",
            ),
        ):
            with self.subTest(text):
                self.setUp()
                fetch.decode.side_effect = err  # type: ignore[attr-defined]
                state = self.run_show()
                self.assertEqual(
                    {g: e["status"] for g, e in state.items()}, {"g3": "served", "g2": "rejected", "g1": "served"}
                )
                self.assertEqual(self.read_served(state, "g3"), b"https://cdn.example/3.mp3")
                self.assertEqual((state["g3"]["duration"], state["g3"]["error"]), (None, text))

    def test_decodes_up_to_the_cap(self) -> None:
        self.limits = config.Limits(max_episode_s=3600)
        self.run_show()
        decoded = fetch.decode.call_args.kwargs  # type: ignore[attr-defined]
        self.assertEqual((decoded["max_seconds"], decoded["timeout"]), (3600, 150))

    def test_downloads_within_the_size_and_deadline(self) -> None:
        self.limits = config.Limits(max_episode_bytes=5, download_deadline_s=60)
        self.run_show()
        downloaded = fetch.download.call_args.kwargs  # type: ignore[attr-defined]
        self.assertEqual((downloaded["max_bytes"], downloaded["deadline_s"]), (5, 60))

    def test_ffmpeg_reads_episodes_as_episode_formats_only(self) -> None:
        self.run_show()
        for tool in (fetch.decode, fetch.write_cut):
            self.assertEqual(tool.call_args.kwargs["formats"], audio.EPISODE_FORMATS)  # type: ignore[attr-defined]

    def test_rejects_an_unfetchable_download(self) -> None:
        fetch.download.side_effect = net.UnfetchableError("InvalidURL: nonnumeric port")  # type: ignore[attr-defined]
        state = self.run_show()
        self.assertEqual({e["status"] for e in state.values()}, {"rejected"})
        self.assertEqual(state["g3"]["error"], "InvalidURL: nonnumeric port")

    def test_rejects_a_download_past_the_size_cap(self) -> None:
        fetch.download.side_effect = net.TooLargeError("over 1073741824 bytes")  # type: ignore[attr-defined]
        state = self.run_show()
        self.assertEqual({e["status"] for e in state.values()}, {"rejected"})
        self.assertEqual(state["g3"]["error"], "over 1073741824 bytes")

    def test_an_os_error_after_downloading_is_retried_and_leaves_nothing(self) -> None:
        # ffmpeg missing, a full disk, the OOM killer: the machine's problem.
        fetch.check_audio.side_effect = ChildProcessError("ffprobe killed by signal 9")  # type: ignore[attr-defined]
        with self.assertRaises(ChildProcessError):
            fetch.run_show(show(start=3), self.workdir, self.out, "https://ours.example/", self.limits)
        fetch.check_audio.side_effect = self.fake_check_audio  # type: ignore[attr-defined]
        fetch.decode.side_effect = FileNotFoundError("ffmpeg")  # type: ignore[attr-defined]
        with self.assertRaises(FileNotFoundError):
            fetch.run_show(show(start=3), self.workdir, self.out, "https://ours.example/", self.limits)
        fetch.find_breaks.side_effect = OSError("no space left")  # type: ignore[attr-defined]
        fetch.decode.side_effect = self.fake_decode  # type: ignore[attr-defined]
        with self.assertRaises(OSError):
            fetch.run_show(show(start=3), self.workdir, self.out, "https://ours.example/", self.limits)
        with open(os.path.join(self.workdir, "fetch", "bb", "state.json")) as f:
            self.assertEqual(json.load(f)["episodes"], {})
        self.assertEqual(os.listdir(os.path.join(self.out, "bb")), [])
        self.assertEqual(os.listdir(os.path.join(self.workdir, "fetch", "bb", "downloads")), [])

    def test_an_unreachable_feed_changes_nothing(self) -> None:
        self.run_show()
        before = self.served_feed()
        fetch.fetch_feed.side_effect = OSError("no route to host")  # type: ignore[attr-defined]
        fetch.run_show(show(start=3), self.workdir, self.out, "https://ours.example/", self.limits)
        self.assertEqual(self.served_feed(), before)

    def put_local(self, inbox: str, day: int) -> None:
        """A file in a dir show's directory, holding what day_of reads."""
        path = os.path.join(inbox, f"ep {day}.mp3")
        with open(path, "w") as f:
            f.write(f"local/{day}.mp3")
        t = (datetime.datetime.now(UTC) - datetime.timedelta(days=10 - day)).timestamp()
        os.utime(path, (t, t))

    def test_a_dir_show_cuts_its_files_in_place_of_a_feed(self) -> None:
        inbox = tempfile.mkdtemp()
        for day in (1, 2, 3):
            self.put_local(inbox, day)
        state = self.run_show(show(feed=None, dir=inbox, start=3))

        fetch.fetch_feed.assert_not_called()  # type: ignore[attr-defined]
        fetch.download.assert_not_called()  # type: ignore[attr-defined]
        self.assertEqual(
            {g: e["status"] for g, e in state.items()},
            {"ep 3.mp3": "served", "ep 2.mp3": "rejected", "ep 1.mp3": "served"},
        )
        self.assertEqual(self.read_served(state, "ep 3.mp3"), b"cut [(0.0, 10), (40, 100)] of local/3.mp3")
        self.assertEqual(
            self.served_feed(),
            [(g, f"https://ours.example/bb/{urllib.parse.quote(state[g]['file'])}") for g in ("ep 3.mp3", "ep 1.mp3")],
        )
        with open(os.path.join(self.out, "bb", "feed.xml"), "rb") as f:
            self.assertNotIn(b"file:", f.read())
        # Its files are the user's: read, never moved or deleted.
        self.assertEqual(sorted(os.listdir(inbox)), ["ep 1.mp3", "ep 2.mp3", "ep 3.mp3"])
        self.assertEqual(os.listdir(os.path.join(self.workdir, "fetch", "bb", "downloads")), [])

    def test_a_dir_show_cuts_a_new_file_next_run_and_serves_one_since_removed(self) -> None:
        inbox = tempfile.mkdtemp()
        self.put_local(inbox, 1)
        s = show(feed=None, dir=inbox, start=3)
        self.run_show(s)
        os.remove(os.path.join(inbox, "ep 1.mp3"))
        self.put_local(inbox, 3)
        state = self.run_show(s)
        self.assertEqual([g for g, _ in self.served_feed()], ["ep 3.mp3", "ep 1.mp3"])
        self.assertEqual(state["ep 3.mp3"]["cuts"], [[10, 40]])

    def test_a_dir_show_whose_dir_is_empty_writes_an_empty_feed(self) -> None:
        state = self.run_show(show(feed=None, dir=tempfile.mkdtemp()))
        self.assertEqual(state, {})
        self.assertEqual(self.served_feed(), [])

    def test_a_dir_show_whose_dir_is_missing_changes_nothing(self) -> None:
        missing = os.path.join(tempfile.mkdtemp(), "nope")
        fetch.run_show(show(feed=None, dir=missing), self.workdir, self.out, "https://ours.example/", self.limits)
        fetch.log.assert_called_once()  # type: ignore[attr-defined]
        self.assertEqual(fetch.log.call_args.args[0], "feed_failed")  # type: ignore[attr-defined]
        self.assertEqual(os.listdir(os.path.join(self.out, "bb")), [])

    def test_a_dir_shows_file_past_the_size_cap_is_rejected(self) -> None:
        inbox = tempfile.mkdtemp()
        self.put_local(inbox, 1)
        self.limits = config.Limits(max_episode_bytes=3)
        state = self.run_show(show(feed=None, dir=inbox))
        self.assertEqual(state["ep 1.mp3"]["status"], "rejected")


class RunShowCoverTest(RunShowCase):
    """The cover, in a pass over a show: cover.render joins what it's given."""

    ART = "https://cdn.example/art.jpg"

    def setUp(self) -> None:
        super().setUp()
        self.feed_xml = self.with_art(self.ART)
        self.overlay = os.path.join(self.workdir, "badge.png")
        with open(self.overlay, "wb") as f:
            f.write(b"badge")
        self.render = mock.Mock(side_effect=self.fake_render)
        self.upstream_art = mock.Mock(side_effect=self.fake_upstream_art)
        for name, fake in (("render", self.render), ("upstream_art", self.upstream_art)):
            patcher = mock.patch.object(cover, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    @staticmethod
    def fake_render(art: bytes | None, overlay: bytes | None, backdrop: bool = False) -> bytes:
        return (art or b"") + b"+" + (overlay or b"") + (b" on a backdrop" if backdrop else b"")

    @staticmethod
    def fake_upstream_art(url: str, _directory: str) -> bytes:
        return url.encode()

    @staticmethod
    def with_art(url: str) -> bytes:
        return upstream(ep(1)).replace(b"<item>", f"<image><url>{url}</url></image><item>".encode(), 1)

    def cover_url(self) -> str | None:
        with open(os.path.join(self.out, "bb", "feed.xml"), "rb") as f:
            return feed.cover_url(f.read())

    def covers(self) -> list[str]:
        return [n for n in os.listdir(os.path.join(self.out, "bb")) if n.startswith("cover-")]

    def served_cover(self) -> bytes:
        """The one cover in out, which is the one the feed names."""
        (name,) = self.covers()
        self.assertEqual(self.cover_url(), f"https://ours.example/bb/{name}")
        with open(os.path.join(self.out, "bb", name), "rb") as f:
            return f.read()

    def test_without_settings_upstreams_cover_stays_and_is_not_fetched(self) -> None:
        self.run_show()
        self.assertEqual((self.cover_url(), self.covers()), (self.ART, []))
        self.upstream_art.assert_not_called()

    def test_an_overlay_goes_on_upstreams_cover(self) -> None:
        self.run_show(show(feed_overlay=self.overlay))
        self.assertEqual(self.served_cover(), b"https://cdn.example/art.jpg+badge")

    def test_the_built_in_overlay_goes_on_a_backdrop(self) -> None:
        self.run_show(show(feed_overlay=self.overlay, overlay_backdrop=True))
        self.assertEqual(self.served_cover(), b"https://cdn.example/art.jpg+badge on a backdrop")

    def test_a_cover_is_drawn_once_and_replaced_when_the_art_changes(self) -> None:
        s = show(feed_overlay=self.overlay)
        self.run_show(s)
        self.run_show(s)
        self.assertEqual(self.render.call_count, 1)
        self.feed_xml = self.with_art("https://cdn.example/new.jpg")
        self.run_show(s)
        self.assertEqual(self.served_cover(), b"https://cdn.example/new.jpg+badge")

    def test_an_image_of_our_own_takes_the_place_of_upstreams(self) -> None:
        self.run_show(show(feed_image=self.overlay))
        self.assertEqual(self.served_cover(), b"badge+")
        self.upstream_art.assert_not_called()

    def test_with_no_cover_beneath_the_overlay_is_the_cover(self) -> None:
        self.run_show(show(feed=None, dir=tempfile.mkdtemp(), feed_overlay=self.overlay))
        self.assertEqual(self.served_cover(), b"+badge")

    def test_turning_it_off_puts_upstreams_back(self) -> None:
        self.run_show(show(feed_overlay=self.overlay))
        self.run_show(show())
        self.assertEqual((self.cover_url(), self.covers()), (self.ART, []))

    def test_a_cover_that_fails_leaves_upstreams_and_the_feed_is_still_written(self) -> None:
        for fake, err in (
            (self.upstream_art, net.DownloadError("HTTP Error 404")),
            (self.render, RuntimeError("ffmpeg failed")),
            (self.render, FileNotFoundError("ffmpeg")),
        ):
            with self.subTest(err):
                good, fake.side_effect = fake.side_effect, err
                state = self.run_show(show(feed_overlay=self.overlay))
                fake.side_effect = good
                self.assertEqual((self.cover_url(), self.covers()), (self.ART, []))
                self.assertEqual(state["g1"]["status"], "served")
                self.assertIn("cover_failed", [c.args[0] for c in fetch.log.call_args_list])  # type: ignore[attr-defined]

    def test_a_cover_that_fails_leaves_the_last_good_one(self) -> None:
        self.run_show(show(feed_overlay=self.overlay))
        self.feed_xml = self.with_art("https://cdn.example/new.jpg")
        self.upstream_art.side_effect = net.DownloadError("HTTP Error 404")
        self.run_show(show(feed_overlay=self.overlay))
        self.assertEqual(self.served_cover(), b"https://cdn.example/art.jpg+badge")


class MainTest(unittest.TestCase):
    def test_a_failing_show_does_not_stop_the_others(self) -> None:
        workdir = tempfile.mkdtemp()
        with open(os.path.join(workdir, "config.toml"), "w") as f:
            for name in ("a", "b"):
                f.write(f'[shows.{name}]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')

        def run_show(s: config.Show, *_: object) -> None:
            if s.name == "a":
                raise ValueError("boom")

        ran = mock.Mock(side_effect=run_show)
        logged = mock.Mock()
        args = ["--workdir", workdir, "--out", "o", "--base-url", "https://ours.example/"]
        stderr = io.StringIO()
        with (
            mock.patch.multiple(fetch, run_show=ran, log=logged),
            contextlib.redirect_stderr(stderr),
            self.assertRaises(SystemExit) as exit_,
        ):
            fetch.main(args)
        # The log line says what; the traceback, on stderr, says where.
        self.assertIn("Traceback", stderr.getvalue())
        self.assertIn('raise ValueError("boom")', stderr.getvalue())
        self.assertEqual([c.args[0].name for c in ran.call_args_list], ["a", "b"])
        logged.assert_called_once_with("show_failed", show="a", error="ValueError: boom")
        self.assertEqual(exit_.exception.code, 1)

    def test_each_show_runs_within_the_configs_fetch_limits(self) -> None:
        workdir = tempfile.mkdtemp()
        with open(os.path.join(workdir, "config.toml"), "w") as f:
            f.write('[fetch]\nmax_episode_hours = 1\n[shows.a]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        ran = mock.Mock()
        with mock.patch.object(fetch, "run_show", ran):
            fetch.main(["--workdir", workdir, "--out", "o", "--base-url", "https://ours.example/"])
        self.assertEqual(ran.call_args.args[4], config.Limits(max_episode_s=3600))


class SelfTestTest(unittest.TestCase):
    def test_expat_without_the_large_token_fix_fails(self) -> None:
        ok, detail = fetch.check_expat((2, 5, 0))
        self.assertFalse(ok)
        self.assertIn("2.6.0", detail)

    def test_expat_before_2_7_2_passes_with_a_note(self) -> None:
        ok, detail = fetch.check_expat((2, 7, 1))
        self.assertTrue(ok)
        self.assertIn("2.7.2", detail)

    def test_current_expat_passes(self) -> None:
        self.assertEqual(fetch.check_expat((2, 7, 2)), (True, "expat 2.7.2"))

    def test_out_must_be_a_writable_directory(self) -> None:
        out = tempfile.mkdtemp()
        self.assertTrue(fetch.check_out(out)[0])
        self.assertEqual(os.listdir(out), [])
        not_a_dir = os.path.join(out, "file")
        with open(not_a_dir, "w") as f:
            f.write("x")
        self.assertFalse(fetch.check_out(not_a_dir)[0])

    def test_shows_toml_must_load(self) -> None:
        ok, detail = fetch.check_shows(tempfile.mkdtemp())
        self.assertFalse(ok)
        self.assertIn("config.toml", detail)

    def test_every_shows_cue_clips_must_decode(self) -> None:
        workdir = tempfile.mkdtemp()
        with open(os.path.join(workdir, "config.toml"), "w") as f:
            f.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\n')
        with mock.patch.object(fetch, "load_needles", side_effect=RuntimeError("decode: no such file")):
            ok, detail = fetch.check_shows(workdir)
        self.assertFalse(ok)
        self.assertIn("bb", detail)
        self.assertIn("no such file", detail)

    def test_every_dir_shows_dir_must_be_a_directory(self) -> None:
        workdir = tempfile.mkdtemp()
        with open(os.path.join(workdir, "config.toml"), "w") as f:
            f.write('[shows.bb]\ndir = "inbox"\ntail = "t.wav"\nmax_tail = 1\n')
        with mock.patch.object(fetch, "load_needles"):
            ok, detail = fetch.check_shows(workdir)
            self.assertFalse(ok)
            self.assertIn("[bb]", detail)
            self.assertIn("inbox", detail)
            os.mkdir(os.path.join(workdir, "inbox"))
            ok, _ = fetch.check_shows(workdir)
            self.assertTrue(ok)

    def test_every_shows_cover_images_must_draw(self) -> None:
        workdir = tempfile.mkdtemp()
        with open(os.path.join(workdir, "config.toml"), "w") as f:
            f.write('[shows.bb]\nfeed = "f"\ntail = "t.wav"\nmax_tail = 1\nfeed_overlay = "badge.png"\n')
        with mock.patch.object(fetch, "load_needles"), mock.patch.object(cover, "render") as render:
            ok, detail = fetch.check_shows(workdir)  # no badge.png
            self.assertFalse(ok)
            self.assertIn("[bb] cover", detail)
            with open(os.path.join(workdir, "badge.png"), "wb") as f:
                f.write(b"badge")
            self.assertTrue(fetch.check_shows(workdir)[0])
            render.assert_called_once_with(None, b"badge", backdrop=False)
            render.side_effect = RuntimeError("cover: overlay is not a PNG or JPEG")
            ok, detail = fetch.check_shows(workdir)
        self.assertFalse(ok)
        self.assertIn("not a PNG or JPEG", detail)

    def test_ffmpeg_check_needs_ffprobe(self) -> None:
        tool = {
            "ffmpeg": mock.Mock(),
            "decode": mock.Mock(side_effect=[np.zeros(4 * 8000), np.zeros(3 * 8000)]),
            "write_cut": mock.Mock(),
            "check_audio": mock.Mock(side_effect=FileNotFoundError("ffprobe")),
        }
        with mock.patch.multiple(fetch, **tool):
            ok, detail = fetch.check_ffmpeg()
        self.assertFalse(ok)
        self.assertIn("ffprobe", detail)

    def test_runs_every_check_and_fails_if_any_does(self) -> None:
        checks = {
            "check_ffmpeg": mock.Mock(return_value=(True, "ok")),
            "check_expat": mock.Mock(return_value=(False, "too old")),
            "check_shows": mock.Mock(return_value=(True, "1 show")),
            "check_out": mock.Mock(return_value=(True, "writable")),
        }
        logged = mock.Mock()
        with mock.patch.multiple(fetch, log=logged, **checks):
            self.assertFalse(fetch.self_test("w", "o"))
        self.assertEqual(
            [(c.kwargs["check"], c.kwargs["ok"]) for c in logged.call_args_list],
            [("ffmpeg", True), ("expat", False), ("shows", True), ("out", True)],
        )

    def test_debug_logs_to_stderr(self) -> None:
        args = ["--self-test", "--debug", "--workdir", "w", "--out", "o", "--base-url", "https://ours.example/"]
        with (
            mock.patch.object(fetch, "self_test", return_value=True),
            mock.patch.object(fetch.logging, "basicConfig") as configured,
            self.assertRaises(SystemExit),
        ):
            fetch.main(args)
        self.assertEqual(configured.call_args.kwargs["level"], fetch.logging.DEBUG)
        self.assertIs(configured.call_args.kwargs["stream"], sys.stderr)

    def test_main_exits_1_when_the_self_test_fails(self) -> None:
        args = ["--self-test", "--workdir", "w", "--out", "o", "--base-url", "https://ours.example/"]
        with mock.patch.object(fetch, "self_test", return_value=False), self.assertRaises(SystemExit) as exit_:
            fetch.main(args)
        self.assertEqual(exit_.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
