"""Tests for cue: finding a cue clip from times it was heard, and checking it.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import contextlib
import dataclasses
import datetime
import io
import os
import random
import shutil
import tempfile
import unittest
import wave
from unittest import mock

import numpy as np

from matrilysin import audio, cue, match
from matrilysin.feed import Episode
from matrilysin.match import RATE

NEWEST = datetime.datetime(2026, 12, 1, tzinfo=datetime.UTC)

CUE_S = 4.0
LENGTH_S = 4.0
SLOP_S = 2.0


def noise(rng: np.random.Generator, seconds: float, level: float) -> np.ndarray:
    return level * rng.standard_normal(round(seconds * RATE))


class ParseOccurrenceTest(unittest.TestCase):
    def test_reads_seconds_minutes_and_hours(self) -> None:
        self.assertEqual(cue.parse_occurrence("ep.mp3@75.5"), ("ep.mp3", 75.5))
        self.assertEqual(cue.parse_occurrence("ep.mp3@12:34"), ("ep.mp3", 754.0))
        self.assertEqual(cue.parse_occurrence("ep.mp3@1:02:03.25"), ("ep.mp3", 3723.25))

    def test_the_time_is_after_the_last_at_sign(self) -> None:
        self.assertEqual(cue.parse_occurrence("me@home/ep.mp3@0:10"), ("me@home/ep.mp3", 10.0))

    def test_rejects_what_is_not_file_at_time(self) -> None:
        for bad in ("ep.mp3", "@0:10", "ep.mp3@", "ep.mp3@ten", "ep.mp3@1:2:3:4", "ep.mp3@-5"):
            with self.subTest(bad), self.assertRaises(ValueError):
                cue.parse_occurrence(bad)


class FindClipTest(unittest.TestCase):
    """Three occurrences of a 4 s cue, each followed by a different ad and
    preceded by different show audio, given with timestamps up to 1 s out. The
    host talks over the first 0.5 s of one and the first 1 s of another."""

    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.cue = noise(rng, CUE_S, 1000)
        self.windows: list[cue.Window] = []
        # Each: where the cue starts in its window, the error in the time given,
        # and how many seconds of it are talked over.
        for true_at, error, talk in ((2.0, 0.0, 0.0), (2.6, -0.6, 0.5), (1.0, 1.0, 1.0)):
            w = noise(rng, LENGTH_S + 2 * SLOP_S, 1000)
            k = round(true_at * RATE)
            w[k : k + self.cue.size] = self.cue
            w[k : k + round(talk * RATE)] += noise(rng, talk, 10000)
            self.windows.append(cue.Window(f"w{len(self.windows)}", w, 100.0, round((true_at + error) * RATE)))

    def test_the_clip_is_the_stretch_every_occurrence_shares(self) -> None:
        clip = cue.find_clip(self.windows, LENGTH_S)
        # The cue less its first second, which one occurrence has talked over,
        # and up to a frame at each edge.
        self.assertGreaterEqual(clip.samples.size / RATE, CUE_S - 1.0 - 2 * cue.FRAME_S - 0.01)
        score = match.similarity(self.cue, clip.samples)
        self.assertAlmostEqual(int(np.argmax(score)) / RATE, 1.0 + cue.FRAME_S / 2, delta=cue.FRAME_S / 2 + 0.01)
        self.assertGreater(float(score.max()), 0.99)
        self.assertGreater(clip.score, 0.99)

    def test_the_clip_never_takes_in_audio_either_side_of_the_shared_stretch(self) -> None:
        # Its edges are the edges of matches: a clip that ran on past the cue
        # would cut show audio either side of a break.
        clip = cue.find_clip(self.windows, LENGTH_S)
        start = int(np.argmax(match.similarity(self.cue, clip.samples)))
        self.assertGreaterEqual(start, 1.0 * RATE)
        self.assertLessEqual(start + clip.samples.size, self.cue.size)

    def test_a_loud_cue_in_quiet_audio_does_not_reach_past_its_edges(self) -> None:
        # A frame with a little loud cue in it scores high however little: the
        # cue's energy swamps the quiet audio's.
        rng = np.random.default_rng(11)
        windows: list[cue.Window] = []
        for i, true_at in enumerate((2.0, 2.4, 1.7)):
            w = noise(rng, LENGTH_S + 2 * SLOP_S, 30)
            k = round(true_at * RATE)
            w[k : k + self.cue.size] = self.cue
            windows.append(cue.Window(f"w{i}", w, 0.0, round(2.0 * RATE)))
        clip = cue.find_clip(windows, LENGTH_S)
        self.assertLessEqual(clip.samples.size, self.cue.size)
        start = int(np.argmax(match.similarity(self.cue, clip.samples)))
        self.assertLessEqual(start + clip.samples.size, self.cue.size)
        self.assertGreater(clip.samples.size, self.cue.size - 2 * cue.FRAME_S * RATE - 1)

    def test_says_where_the_clip_starts_in_each_episode(self) -> None:
        clip = cue.find_clip(self.windows, LENGTH_S)
        offset = clip.at[clip.source] - 100.0 - (2.0, 2.6, 1.0)[clip.source]
        for i, true_at in enumerate((2.0, 2.6, 1.0)):
            self.assertAlmostEqual(clip.at[i], 100.0 + true_at + offset, delta=0.002)

    def test_an_occurrence_with_its_polarity_inverted_gives_the_same_clip(self) -> None:
        want = cue.find_clip(self.windows, LENGTH_S)
        for i in range(len(self.windows)):
            with self.subTest(inverted=i):
                windows = list(self.windows)
                windows[i] = dataclasses.replace(windows[i], samples=-windows[i].samples)
                clip = cue.find_clip(windows, LENGTH_S)
                self.assertEqual((clip.source, clip.at, clip.samples.size), (want.source, want.at, want.samples.size))
                self.assertAlmostEqual(clip.score, want.score)

    def test_an_occurrence_whose_polarity_flips_partway_only_agrees_up_to_there(self) -> None:
        # Polarity is one per occurrence: letting each frame choose would double
        # the chances for audio that differs to look alike.
        k = round((2.0 + 3.0) * RATE)
        self.windows[0].samples[k:] *= -1
        clip = cue.find_clip(self.windows, LENGTH_S)
        self.assertLessEqual(clip.samples.size / RATE, 2.0)

    def test_an_occurrence_without_the_cue_is_named(self) -> None:
        rng = np.random.default_rng(8)
        self.windows[1] = cue.Window("wrong", noise(rng, LENGTH_S + 2 * SLOP_S, 1000), 0.0, round(SLOP_S * RATE))
        with self.assertRaisesRegex(cue.CueError, "wrong"):
            cue.find_clip(self.windows, LENGTH_S)

    def test_too_little_agreement_is_an_error_not_a_tiny_clip(self) -> None:
        with self.assertRaisesRegex(cue.CueError, "agree"):
            cue.find_clip(self.windows, LENGTH_S, min_length_s=3.5)

    def test_lines_up_from_a_source_whose_cue_is_talked_over_where_it_was_said_to_start(self) -> None:
        # w1 was said to start 0.6 s early, and its first 0.5 s is talked over:
        # only a probe from the end of where its cue should be is clean.
        offsets, _, worst, _ = cue.align(self.windows, 1, LENGTH_S, RATE)
        self.assertGreater(worst, 0.99)
        self.assertEqual(offsets, [round(-0.6 * RATE), 0, round(-1.6 * RATE)])

    def test_lining_up_says_which_occurrences_are_inverted(self) -> None:
        self.windows[2] = dataclasses.replace(self.windows[2], samples=-self.windows[2].samples)
        _, polarities, _, _ = cue.align(self.windows, 0, LENGTH_S, RATE)
        self.assertEqual(polarities, [1, 1, -1])

    def test_a_cue_longer_than_the_windows_is_noted(self) -> None:
        rng = np.random.default_rng(10)
        windows = [
            cue.Window(f"w{i}", np.concatenate((noise(rng, lead, 1000), self.cue[: 3 * RATE])), 0.0, RATE)
            for i, lead in enumerate((1.0, 1.3, 0.8))
        ]
        clip = cue.find_clip(windows, 2.0)
        self.assertTrue(any("--length" in n for n in clip.notes), clip.notes)
        self.assertFalse(any("--slop" in n for n in clip.notes), clip.notes)

    def test_shared_audio_from_the_start_of_the_windows_is_noted_with_its_window(self) -> None:
        # Each window starts partway through the cue: what they share may start
        # earlier than any time given less --slop.
        rng = np.random.default_rng(12)
        windows = [
            cue.Window(f"w{i}", np.concatenate((self.cue[round(skip * RATE) :], noise(rng, 3.0, 1000))), 0.0, 0)
            for i, skip in enumerate((1.0, 1.3, 0.8))
        ]
        clip = cue.find_clip(windows, 2.0)
        start_notes = [n for n in clip.notes if "--slop" in n]
        self.assertEqual(len(start_notes), 1, clip.notes)
        self.assertIn("w1", start_notes[0])  # its window starts latest in the cue
        self.assertFalse(any("--length" in n for n in clip.notes), clip.notes)


class SparseCueTest(unittest.TestCase):
    """A 3 s cue that is mostly a quiet bed between two short loud hits, at 0.5
    s and 2.5 s. Each occurrence has its own room tone under the bed, so the
    quiet stretch agrees only loosely between them, and show audio louder than
    the bed either side."""

    HITS = ((0.5, 0.7), (2.5, 2.7))

    def setUp(self) -> None:
        self.rng = np.random.default_rng(21)
        self.cue = noise(self.rng, 3.0, 30)
        for a, b in self.HITS:
            self.cue[round(a * RATE) : round(b * RATE)] = noise(self.rng, b - a, 1000)

    def windows(self, cue_audio: list[np.ndarray], room: float = 20, show: float = 300) -> list[cue.Window]:
        out: list[cue.Window] = []
        for i, (true_at, c) in enumerate(zip((2.0, 2.3, 1.8), cue_audio, strict=True)):
            w = noise(self.rng, LENGTH_S + 2 * SLOP_S, show)
            k = round(true_at * RATE)
            w[k : k + c.size] = c + noise(self.rng, c.size / RATE, room)
            out.append(cue.Window(f"w{i}", w, 0.0, round(2.0 * RATE)))
        return out

    def where(self, clip: cue.Clip) -> tuple[float, float]:
        """The clip's start and end in the cue, in seconds."""
        start = int(np.argmax(match.similarity(self.cue, clip.samples)))
        return start / RATE, (start + clip.samples.size) / RATE

    def test_the_clip_runs_from_the_first_hit_to_the_last(self) -> None:
        clip = cue.find_clip(self.windows([self.cue] * 3), 3.0)
        start, end = self.where(clip)
        # Within the hits, up to a frame and a step in from their outer edges.
        self.assertGreaterEqual(start, self.HITS[0][0])
        self.assertLessEqual(start, self.HITS[0][0] + cue.FRAME_S + cue.STEP_S + 0.01)
        self.assertLessEqual(end, self.HITS[1][1])
        self.assertGreaterEqual(end, self.HITS[1][1] - cue.FRAME_S - cue.STEP_S - 0.01)
        self.assertGreater(clip.score, match.DEFAULT_THRESH)

    def test_hits_at_the_cue_edges_next_to_quiet_show_audio_are_still_the_edges(self) -> None:
        # Show audio as quiet as the bed either side must not be taken for more
        # of it.
        a, b = round(self.HITS[0][0] * RATE), round(self.HITS[1][1] * RATE)
        self.cue = self.cue[a:b]
        clip = cue.find_clip(self.windows([self.cue] * 3, show=30), 2.2)
        start, end = self.where(clip)
        self.assertGreaterEqual(start, 0)
        self.assertLessEqual(end, self.cue.size / RATE)
        self.assertGreater(end - start, 1.5)

    def test_never_bridges_audio_that_differs_between_occurrences(self) -> None:
        # The hits are the same distance apart each time, but what is between
        # them differs: show audio, not cue. No stretch of the cue agrees for
        # --min-length, so there is no clip.
        cues: list[np.ndarray] = []
        for _ in range(3):
            c = self.cue.copy()
            a, b = round(self.HITS[0][1] * RATE), round(self.HITS[1][0] * RATE)
            c[a:b] = noise(self.rng, (b - a) / RATE, 30)
            cues.append(c)
        with self.assertRaisesRegex(cue.CueError, "agree"):
            cue.find_clip(self.windows(cues), 3.0)

    def test_never_bridges_silence(self) -> None:
        # Silence is no evidence the occurrences share anything.
        c = self.cue.copy()
        c[round(self.HITS[0][1] * RATE) : round(self.HITS[1][0] * RATE)] = 0
        windows = self.windows([c] * 3, room=0)
        with self.assertRaisesRegex(cue.CueError, "agree"):
            cue.find_clip(windows, 3.0)


class BestCorrelationTest(unittest.TestCase):
    def test_takes_an_inverted_match_only_if_clearly_better(self) -> None:
        clip = noise(np.random.default_rng(30), 1.0, 1000)
        half = clip.size // 2
        for inverted_level, at, sign in ((1.02, 0, 1), (1.5, half, -1)):
            with self.subTest(inverted_level=inverted_level):
                hay = np.zeros(clip.size + half)
                hay[: clip.size] += clip
                hay[half:] -= inverted_level * clip
                k, score = cue.best_correlation(hay, clip)
                self.assertEqual((k, np.sign(score)), (at, sign))


class CheckTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(9)
        self.clip = noise(rng, 3.0, 1000)
        self.episodes = {"a.mp3": noise(rng, 120, 1000), "b.mp3": noise(rng, 60, 1000)}
        for name, at in (("a.mp3", 10.0), ("a.mp3", 70.0), ("b.mp3", 20.0), ("b.mp3", 40.0)):
            k = round(at * RATE)
            self.episodes[name][k : k + self.clip.size] = self.clip
        # A weak one: show audio over the cue, at a time that will be given.
        k = round(70.0 * RATE)
        self.episodes["a.mp3"][k : k + self.clip.size] += noise(rng, 3.0, 2000)

    def test_scores_each_given_time_and_its_quarters(self) -> None:
        given = [("a@10", "a.mp3", 10.0), ("a@70", "a.mp3", 70.0), ("b@20", "b.mp3", 20.0)]
        report = cue.check(self.episodes, self.clip, given)
        found = {f.label: f for f in report.found}
        self.assertGreater(found["a@10"].score, 0.99)
        self.assertGreater(found["b@20"].score, 0.99)
        self.assertLess(found["a@70"].score, 0.8)
        self.assertGreater(found["a@10"].first_quarter, 0.99)
        self.assertGreater(found["a@10"].last_quarter, 0.99)
        self.assertGreater(report.best_miss, 0.3)

    def test_lists_each_episodes_matches_marking_those_at_times_given(self) -> None:
        # c.mp3 has no time given: an episode added to check the clip on.
        rng = np.random.default_rng(13)
        self.episodes["c.mp3"] = noise(rng, 60, 1000)
        self.episodes["c.mp3"][5 * RATE : 5 * RATE + self.clip.size] = self.clip
        given = [("a@10", "a.mp3", 10.0), ("b@20", "b.mp3", 20.0)]
        report = cue.check(self.episodes, self.clip, given)
        got = {f: [(round(m.start, 2), at_given) for m, at_given in ms] for f, ms in report.by_file.items()}
        self.assertEqual(
            got, {"a.mp3": [(10.0, True)], "b.mp3": [(20.0, True), (40.0, False)], "c.mp3": [(5.0, False)]}
        )


class PrintReportTest(unittest.TestCase):
    def test_says_which_episodes_had_no_time_given(self) -> None:
        m = match.Match(5.0, 8.0, 0.97)
        report = cue.Report([cue.Found("a.mp3@0:10", 0.99, 0.99, 0.99)], {"a.mp3": [], "c.mp3": [(m, False)]}, 0.1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cue.print_report(report, 0.8, given_files={"a.mp3"})
        text = out.getvalue()
        self.assertRegex(text, r"a\.mp3: 0 matches")
        self.assertRegex(text, r"c\.mp3 \(no time given\): 1 match: 0:05\.00\* 0\.97")


class PickRandomTest(unittest.TestCase):
    def setUp(self) -> None:
        # Newest first, as parse_feed gives them: one a week for two years.
        self.eps = [
            Episode(f"g{i}", f"ep {i}", (NEWEST - datetime.timedelta(weeks=i)).isoformat(), f"https://x/{i}.mp3")
            for i in range(104)
        ]

    def test_picks_n_distinct_episodes_within_the_window_of_the_newest(self) -> None:
        picked = cue.pick_random(self.eps, 5, 365, random.Random(1))
        self.assertEqual(len({e.guid for e in picked}), 5)
        for e in picked:
            self.assertGreaterEqual(datetime.datetime.fromisoformat(e.published), NEWEST - datetime.timedelta(days=365))

    def test_the_same_seed_picks_the_same_episodes_newest_first(self) -> None:
        a = cue.pick_random(self.eps, 5, 365, random.Random(2))
        self.assertEqual(a, cue.pick_random(self.eps, 5, 365, random.Random(2)))
        self.assertEqual(a, sorted(a, key=lambda e: e.published, reverse=True))

    def test_takes_them_all_when_there_are_too_few(self) -> None:
        self.assertEqual(len(cue.pick_random(self.eps[:3], 5, 365, random.Random(1))), 3)


class SampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.eps = [
            Episode(f"g{i}", t, (NEWEST - datetime.timedelta(weeks=i)).isoformat(), f"https://x/{i}.mp3")
            for i, t in enumerate(("One", "Best of: two", "Three", "Four"))
        ]

        def fake_download(url: str, dest: str) -> None:
            with open(dest, "wb") as f:
                f.write(url.encode())

        self.fetch = mock.patch.object(cue, "fetch_feed", return_value=b"<rss/>").start()
        mock.patch.object(cue, "parse_feed", return_value=self.eps).start()
        self.download = mock.patch.object(cue, "download", side_effect=fake_download).start()
        self.addCleanup(mock.patch.stopall)

    def test_downloads_a_pick_less_excluded_titles_and_saves_it(self) -> None:
        paths = cue.sample("https://feed", 3, self.dir, exclude="best of", seed=1)
        self.assertEqual(len(paths), 3)
        self.assertEqual(self.download.call_count, 3)
        self.assertNotIn("best-of", " ".join(paths))
        self.assertEqual(sorted(paths), sorted(cue.episodes_in(self.dir)))
        self.assertTrue(os.path.exists(os.path.join(self.dir, "selection.json")))

    def test_a_second_run_reuses_the_pick_and_the_downloads(self) -> None:
        first = cue.sample("https://feed", 2, self.dir, seed=1)
        self.fetch.reset_mock()
        self.download.reset_mock()
        self.assertEqual(cue.sample("https://feed", 2, self.dir, seed=99), first)
        self.fetch.assert_not_called()
        self.download.assert_not_called()


class EpisodeFilesTest(unittest.TestCase):
    def test_a_file_given_and_in_dir_is_one_episode_however_it_is_spelled(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.mp3", "b.mp3", "notes.txt"):
                open(os.path.join(d, name), "w").close()
            spelled = d.replace(os.sep, "/") + "/./a.mp3"
            files = cue.episode_files([("x", spelled, 1.0), ("y", spelled, 9.0)], d)
            self.assertEqual(files, [os.path.abspath(os.path.join(d, n)) for n in ("a.mp3", "b.mp3")])


class CutAndCheckTest(unittest.TestCase):
    def test_decodes_episodes_only_as_episode_formats(self) -> None:
        # --feed's downloads are anyone's files: ffmpeg must read them as fetch
        # does, confined to the demuxers an episode can need, and local files.
        rng = np.random.default_rng(14)
        clip = noise(rng, 3.0, 1000)
        hays: dict[str, np.ndarray] = {}
        for name, at in (("a.mp3", 10.0), ("b.mp3", 20.0)):
            hays[name] = noise(rng, 40, 1000)
            hays[name][round(at * RATE) : round(at * RATE) + clip.size] = clip

        def fake_decode(path: str, **_: object) -> np.ndarray:
            return hays[os.path.basename(path)]

        decode = mock.Mock(side_effect=fake_decode)
        args = mock.Mock(dir=None, length=3.0, slop=2.0, thresh=0.8, min_length=1.0)
        with tempfile.TemporaryDirectory() as d:
            args.output = os.path.join(d, "cue.wav")
            occurrences = [("a@10", os.path.abspath("a.mp3"), 10.0), ("b@20", os.path.abspath("b.mp3"), 20.0)]
            with mock.patch.object(cue.audio, "decode", decode), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(cue.cut_and_check(args, occurrences))
        self.assertEqual(decode.call_count, 2)
        for call in decode.call_args_list:
            self.assertEqual(call.kwargs.get("formats"), audio.EPISODE_FORMATS)


class MainTest(unittest.TestCase):
    def test_with_a_feed_and_no_times_it_downloads_and_says_what_next(self) -> None:
        with (
            mock.patch.object(cue, "sample", return_value=["d/2026-01-01-one-abcd1234.mp3"]) as sample,
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            cue.main(["--feed", "https://feed", "--sample", "4", "--dir", "d", "--length", "5"])
        sample.assert_called_once_with("https://feed", 4, "d", exclude=None, seed=None)
        self.assertIn("d/2026-01-01-one-abcd1234.mp3", out.getvalue())
        self.assertIn("@", out.getvalue())  # how to give the times next

    def test_with_no_times_and_no_feed_it_is_a_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
            cue.main(["--length", "5"])
        self.assertEqual(exit_.exception.code, 2)

    def test_sample_needs_a_dir(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
            cue.main(["--feed", "https://feed", "--sample", "4", "--length", "5"])
        self.assertEqual(exit_.exception.code, 2)


class WriteWavTest(unittest.TestCase):
    def test_writes_the_samples_as_8_khz_mono_16_bit(self) -> None:
        samples = np.array([0, 1, -1, 32767, -32768], dtype=np.int16)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cue.wav")
            cue.write_wav(path, samples)
            with wave.open(path, "rb") as f:
                self.assertEqual((f.getnchannels(), f.getsampwidth(), f.getframerate()), (1, 2, RATE))
                self.assertEqual(np.frombuffer(f.readframes(f.getnframes()), "<i2").tolist(), samples.tolist())


if __name__ == "__main__":
    unittest.main()
