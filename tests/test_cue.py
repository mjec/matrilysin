"""Tests for cue: finding a cue clip from times it was heard, and checking it.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import os
import tempfile
import unittest
import wave

import numpy as np

from matrilysin import cue, match
from matrilysin.match import RATE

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
        offsets, worst, _ = cue.align(self.windows, 1, LENGTH_S, RATE)
        self.assertGreater(worst, 0.99)
        self.assertEqual(offsets, [round(-0.6 * RATE), 0, round(-1.6 * RATE)])

    def test_a_cue_longer_than_the_windows_is_noted(self) -> None:
        rng = np.random.default_rng(10)
        windows = [
            cue.Window(f"w{i}", np.concatenate((noise(rng, lead, 1000), self.cue[: 3 * RATE])), 0.0, RATE)
            for i, lead in enumerate((1.0, 1.3, 0.8))
        ]
        clip = cue.find_clip(windows, 2.0)
        self.assertTrue(any("--length" in n for n in clip.notes), clip.notes)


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

    def test_scores_each_given_time_and_flags_matches_at_others(self) -> None:
        given = [("a@10", "a.mp3", 10.0), ("a@70", "a.mp3", 70.0), ("b@20", "b.mp3", 20.0)]
        report = cue.check(self.episodes, self.clip, given)
        found = {f.label: f for f in report.found}
        self.assertGreater(found["a@10"].score, 0.99)
        self.assertGreater(found["b@20"].score, 0.99)
        self.assertLess(found["a@70"].score, 0.8)
        self.assertGreater(found["a@10"].first_quarter, 0.99)
        self.assertGreater(found["a@10"].last_quarter, 0.99)
        self.assertEqual([(f, round(m.start, 2)) for f, m in report.unstated], [("b.mp3", 40.0)])
        self.assertGreater(report.best_miss, 0.3)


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
