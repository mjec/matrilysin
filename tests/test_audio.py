"""Tests for audio.py with subprocess.run patched out: what its calls do with
ffprobe's and ffmpeg's answers. smoke/test_audio.py runs them for real.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import json
import subprocess
import unittest
from typing import Any
from unittest import mock

import numpy as np

from matrilysin import audio
from matrilysin.match import RATE


def ran(returncode: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> mock.Mock:
    return mock.Mock(return_value=subprocess.CompletedProcess([], returncode, stdout, stderr))


def probed(format_name: str, *codec_types: str) -> mock.Mock:
    out = {"streams": [{"codec_type": t} for t in codec_types], "format": {"format_name": format_name}}
    return ran(stdout=json.dumps(out).encode())


def option(args: list[str], name: str) -> str | None:
    """The value after name in args, if it's before the input file."""
    before_input = args[: args.index("-i")] if "-i" in args else args
    return before_input[before_input.index(name) + 1] if name in before_input else None


EPISODE_WHITELIST = ",".join(sorted(audio.EPISODE_FORMATS))


class CheckAudioTest(unittest.TestCase):
    def check(self, run: mock.Mock) -> None:
        with mock.patch.object(audio.subprocess, "run", run):
            audio.check_audio("ep.mp3")

    def test_ffprobe_may_only_read_episode_formats_from_files(self) -> None:
        # The probe is the first thing to parse a hostile file: the fewer
        # demuxers and protocols it can reach, the better.
        run = probed("mp3", "audio")
        self.check(run)
        args: list[str] = run.call_args.args[0]
        self.assertEqual(option(args, "-format_whitelist"), EPISODE_WHITELIST)
        self.assertEqual(option(args, "-protocol_whitelist"), "file")
        self.assertEqual(args[-1], "ep.mp3")

    def test_an_episode_container_with_audio_passes(self) -> None:
        for name in ("mp3", "mov,mp4,m4a,3gp,3g2,mj2", "aac", "ogg"):
            with self.subTest(name):
                self.check(probed(name, "audio"))
        self.check(probed("mov,mp4,m4a,3gp,3g2,mj2", "video", "audio"))  # a video podcast

    def test_other_containers_are_not_audio(self) -> None:
        # An HLS playlist would have ffmpeg fetch its segments; an image is no episode.
        for name in ("hls", "png_pipe", "wav", "concat"):
            with self.subTest(name), self.assertRaisesRegex(audio.NotAudioError, name):
                self.check(probed(name, "audio"))

    def test_a_container_without_audio_is_not_audio(self) -> None:
        with self.assertRaisesRegex(audio.NotAudioError, "no audio stream"):
            self.check(probed("mov,mp4,m4a,3gp,3g2,mj2", "video"))

    def test_what_ffprobe_cannot_read_is_not_audio(self) -> None:
        with self.assertRaisesRegex(audio.NotAudioError, "Invalid data found"):
            self.check(ran(1, stderr=b"ep.mp3: Invalid data found when processing input"))

    def test_a_probe_that_hangs_is_not_audio(self) -> None:
        hung = mock.Mock(side_effect=subprocess.TimeoutExpired(["ffprobe"], 60))
        with self.assertRaisesRegex(audio.NotAudioError, "60"):
            self.check(hung)

    def test_a_killed_probe_is_this_machines_problem(self) -> None:
        # The OOM killer, say: an OSError, so fetch tries again next run.
        with self.assertRaisesRegex(ChildProcessError, "signal 9"):
            self.check(ran(-9))


class FfmpegTest(unittest.TestCase):
    def test_a_killed_ffmpeg_is_this_machines_problem(self) -> None:
        with mock.patch.object(audio.subprocess, "run", ran(-9)), self.assertRaisesRegex(ChildProcessError, "signal 9"):
            audio.ffmpeg("-i", "ep.mp3", context="decode")

    def test_a_failing_ffmpeg_says_why_and_not_how(self) -> None:
        # Its command runs to a thousand characters, and a log line cut short
        # would keep that and lose why.
        with (
            mock.patch.object(audio.subprocess, "run", ran(1, stderr=b"no such file\n")),
            self.assertRaisesRegex(RuntimeError, "^decoding ep.mp3: ffmpeg failed: no such file$"),
        ):
            audio.ffmpeg("-i", "ep.mp3", context="decoding ep.mp3")

    def test_keeps_the_start_of_what_ffmpeg_says_on_one_line(self) -> None:
        # At -loglevel error, ffmpeg's first line is the cause, and what follows
        # is a summary, or the same error again for every frame of a bad file.
        stderr = (
            "[wav @ 0x1] Format not on whitelist 'mp3'\r\n"
            + "[in#0 @ 0x2] Error opening input: Invalid argument\r\n" * 500
            + "Error opening input files: Invalid argument\r\n"
        )
        with (
            mock.patch.object(audio.subprocess, "run", ran(1, stderr=stderr.encode())),
            self.assertRaises(RuntimeError) as raised,
        ):
            audio.ffmpeg("-i", "ep.mp3", context="decoding ep.mp3")
        message = str(raised.exception)
        self.assertTrue(
            message.startswith(
                "decoding ep.mp3: ffmpeg failed: [wav @ 0x1] Format not on whitelist 'mp3'; "
                "[in#0 @ 0x2] Error opening input: Invalid argument"
            ),
            message,
        )
        self.assertNotIn("\n", message)
        self.assertLessEqual(len(message), len("decoding ep.mp3: ffmpeg failed: ") + audio.STDERR_CHARS)

    def test_logs_the_whole_command_for_debugging(self) -> None:
        with mock.patch.object(audio.subprocess, "run", ran()), self.assertLogs("matrilysin.audio", "DEBUG") as logs:
            audio.ffmpeg("-i", "my ep.mp3", context="decoding")
        self.assertEqual(logs.output, ["DEBUG:matrilysin.audio:ffmpeg -nostdin -loglevel error -y -i 'my ep.mp3'"])

    def test_passes_its_timeout_on(self) -> None:
        run = ran()
        with mock.patch.object(audio.subprocess, "run", run):
            audio.ffmpeg("-i", "ep.mp3", context="decode", timeout=5)
        self.assertEqual(run.call_args.kwargs["timeout"], 5)


class DecodeTest(unittest.TestCase):
    def decode(self, seconds: float, **kwargs: Any) -> tuple[np.ndarray[Any, Any], mock.Mock]:
        run = ran(stdout=np.zeros(round(seconds * RATE), np.int16).tobytes())
        with mock.patch.object(audio.subprocess, "run", run):
            return audio.decode("ep.mp3", **kwargs), run

    def test_stops_decoding_at_max_seconds(self) -> None:
        samples, run = self.decode(10, max_seconds=60)
        self.assertEqual(samples.size, 10 * RATE)
        args: list[str] = run.call_args.args[0]
        self.assertEqual(args[args.index("-t") + 1], "60")

    def test_reaching_max_seconds_is_an_error_not_a_short_episode(self) -> None:
        # A truncated decode would plan cuts on the first part and end the cut
        # file there: the rest of the episode, cut.
        with self.assertRaisesRegex(audio.TooLongError, "60"):
            self.decode(60, max_seconds=60)

    def test_decodes_on_the_files_own_timeline(self) -> None:
        # write_cut's inpoints are file timestamps: sample k must be time k/RATE
        # there, with silence for a start offset or a gap.
        _, run = self.decode(1)
        args: list[str] = run.call_args.args[0]
        self.assertIn("-copyts", args)
        self.assertEqual(args[args.index("-af") + 1], "aresample=async=1:first_pts=0")

    def test_no_cap_without_max_seconds(self) -> None:
        samples, run = self.decode(10)
        self.assertEqual(samples.size, 10 * RATE)
        self.assertNotIn("-t", run.call_args.args[0])

    def test_confined_to_formats_and_files_when_given_formats(self) -> None:
        _, run = self.decode(10, formats=audio.EPISODE_FORMATS)
        args: list[str] = run.call_args.args[0]
        self.assertEqual(option(args, "-format_whitelist"), EPISODE_WHITELIST)
        self.assertEqual(option(args, "-protocol_whitelist"), "file")

    def test_unconfined_without_formats(self) -> None:
        # Cue clips are WAV, and plot takes whatever it's given.
        _, run = self.decode(10)
        self.assertNotIn("-format_whitelist", run.call_args.args[0])
        self.assertNotIn("-protocol_whitelist", run.call_args.args[0])


class WriteCutTest(unittest.TestCase):
    def write_cut(self, **kwargs: Any) -> list[str]:
        run = ran()
        with mock.patch.object(audio.subprocess, "run", run):
            audio.write_cut("ep.mp3", "cut.mp3", [(0.0, 1.0)], **kwargs)
        return run.call_args.args[0]

    def test_confined_to_concat_formats_and_files_when_given_formats(self) -> None:
        # The concat demuxer passes the whitelist on to the file it opens.
        args = self.write_cut(formats=audio.EPISODE_FORMATS)
        self.assertEqual(option(args, "-format_whitelist"), "concat," + EPISODE_WHITELIST)
        self.assertEqual(option(args, "-protocol_whitelist"), "file")

    def test_unconfined_without_formats(self) -> None:
        self.assertNotIn("-format_whitelist", self.write_cut())


class WriteSnippetTest(unittest.TestCase):
    def write_snippet(self, **kwargs: Any) -> list[str]:
        run = ran()
        with mock.patch.object(audio.subprocess, "run", run):
            audio.write_snippet("ep.mp3", "snip.mp3", 1.0, 2.0, **kwargs)
        return run.call_args.args[0]

    def test_confined_to_formats_and_files_when_given_formats(self) -> None:
        args = self.write_snippet(formats=audio.EPISODE_FORMATS)
        self.assertEqual(option(args, "-format_whitelist"), EPISODE_WHITELIST)
        self.assertEqual(option(args, "-protocol_whitelist"), "file")

    def test_unconfined_without_formats(self) -> None:
        self.assertNotIn("-format_whitelist", self.write_snippet())


if __name__ == "__main__":
    unittest.main()
