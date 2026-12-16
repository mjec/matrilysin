"""Smoke tests for matrilysin fetch against a real ffmpeg: its self-test, and
one pass over a generated episode from a file:// feed, its audio served over
http from 127.0.0.1 (fetch refuses other enclosure schemes), and one from a
dir show's directory. Like test_audio, these
fail without ffmpeg, and make their audio with ffmpeg's lavfi source.

Run from the repository root:
    uv run python -m unittest discover -s smoke -t . -v
"""

import contextlib
import functools
import http.server
import io
import json
import os
import pathlib
import shutil
import tempfile
import threading
import unittest
from xml.etree import ElementTree

from matrilysin import audio, fetch
from matrilysin.match import RATE

ITUNES = {"itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd"}


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass


class FetchSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not on PATH; the smoke tests need it")
        self.tmp = tempfile.mkdtemp(prefix="matrilysin-smoke-")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.workdir = os.path.join(self.tmp, "work")
        self.out = os.path.join(self.tmp, "out")
        self.upstream = os.path.join(self.tmp, "upstream")
        for d in (os.path.join(self.workdir, "cues"), self.out, self.upstream):
            os.makedirs(d)
        # The tail cue: 2 s of seeded pink noise, unlike the tones around it.
        self.cue = os.path.join(self.workdir, "cues", "tail.wav")
        noise = "anoisesrc=duration=2:color=pink:seed=7:amplitude=0.5"
        audio.ffmpeg("-f", "lavfi", "-i", noise, "-ar", str(RATE), "-ac", "1", self.cue, context="cue")
        handler = functools.partial(QuietHandler, directory=self.upstream)
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.upstream_url = f"http://127.0.0.1:{server.server_address[1]}"
        with open(os.path.join(self.workdir, "config.toml"), "w") as f:
            f.write(f'[shows.t]\nfeed = "{pathlib.Path(self.upstream, "feed.xml").as_uri()}"\n')
            f.write('tail = "cues/tail.wav"\nmax_tail = 30\n')

    def test_the_self_test_passes(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            passed = fetch.self_test(self.workdir, self.out)
        logs = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertTrue(passed, logs)
        self.assertEqual([x["check"] for x in logs], ["ffmpeg", "expat", "shows", "out"])

    def make_episode(self, episode: str) -> None:
        """60 s of show, the tail cue, then 20 s of post-roll."""
        audio.ffmpeg(
            *("-f", "lavfi", "-i", "sine=frequency=330:duration=60:sample_rate=44100"),
            *("-i", self.cue),
            *("-f", "lavfi", "-i", "sine=frequency=500:duration=20:sample_rate=44100"),
            *("-filter_complex", "[1]aresample=44100[t];[0][t][2]concat=n=3:v=0:a=1"),
            *("-c:a", "libmp3lame", "-b:a", "64k", episode),
            context="episode",
        )

    def test_a_tail_is_cut_from_a_generated_episode(self) -> None:
        self.make_episode(os.path.join(self.upstream, "ep1.mp3"))
        with open(os.path.join(self.upstream, "feed.xml"), "w") as f:
            f.write(
                '<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>'
                "<item><title>One</title><guid>e1</guid><pubDate>Mon, 07 Dec 2026 10:00:00 +0000</pubDate>"
                f'<enclosure url="{self.upstream_url}/ep1.mp3" length="1" type="audio/mpeg"/></item>'
                "</channel></rss>"
            )
        self.assert_served_cut_at_the_cue()

    def test_a_tail_is_cut_from_a_generated_episode_in_a_dir(self) -> None:
        episode = os.path.join(self.upstream, "One.mp3")
        self.make_episode(episode)
        os.utime(episode, (0, 0))  # long settled
        with open(os.path.join(self.workdir, "config.toml"), "w") as f:
            f.write(f'[shows.t]\ndir = "{pathlib.Path(self.upstream).as_posix()}"\n')
            f.write('tail = "cues/tail.wav"\nmax_tail = 30\n')
        self.assert_served_cut_at_the_cue()
        self.assertTrue(os.path.exists(episode))

    def assert_served_cut_at_the_cue(self) -> None:
        """Run fetch, and check its one episode is served cut at the tail."""
        with contextlib.redirect_stdout(io.StringIO()):
            fetch.main(["--workdir", self.workdir, "--out", self.out, "--base-url", "https://ours.example/"])

        channel = ElementTree.parse(os.path.join(self.out, "t", "feed.xml")).getroot().find("channel")
        assert channel is not None
        enclosure = channel.find("item/enclosure")
        assert enclosure is not None
        url = enclosure.get("url", "")
        served = os.path.join(self.out, "t", url.removeprefix("https://ours.example/t/"))
        self.assertTrue(os.path.exists(served), url)
        self.assertEqual(enclosure.get("length"), str(os.path.getsize(served)))
        # Cut at the cue, with the same slack as test_audio's cuts.
        self.assertAlmostEqual(audio.decode(served).size / RATE, 60, delta=0.1)
        self.assertEqual(channel.findtext("item/itunes:duration", namespaces=ITUNES), "00:01:00")


if __name__ == "__main__":
    unittest.main()
