"""Tests for the matcher: similarity scores and finding cues.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import unittest

import numpy as np

from matrilysin import match


class FindCueTest(unittest.TestCase):
    RATE = 1000

    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        # A cue 20 dB quieter than the "show": the case cutbynoise's unnormalised
        # score missed.
        self.cue = 300 * rng.standard_normal(2 * self.RATE)
        self.hay = 3000 * rng.standard_normal(120 * self.RATE)
        for at in (30, 80):
            self.hay[at * self.RATE : at * self.RATE + self.cue.size] = self.cue

    def test_finds_a_quiet_cue_in_loud_audio_with_a_score_near_one(self) -> None:
        matches, best_miss = match.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([(x.start, x.end) for x in matches], [(30.0, 32.0), (80.0, 82.0)])
        for x in matches:
            self.assertGreater(x.score, 0.99)
        self.assertLess(best_miss, 0.2)

    def test_finds_a_cue_with_its_polarity_inverted(self) -> None:
        # Some episodes are mastered upside down, which sounds the same.
        self.hay[80 * self.RATE : 80 * self.RATE + self.cue.size] *= -1
        matches, best_miss = match.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [30.0, 80.0])
        for x in matches:
            self.assertGreater(x.score, 0.99)
        self.assertLess(best_miss, 0.2)

    def test_an_inverted_match_displaces_a_plain_one_only_if_clearly_better(self) -> None:
        # A tonal cue nearly matches its own inverse half a cycle away, so a near
        # tie is no evidence of inversion, and must not move a cut's edge.
        half = self.cue.size // 2
        for inverted_level, start in ((1.02, 80.0), (1.5, 81.0)):
            with self.subTest(inverted_level=inverted_level):
                hay = self.hay.copy()
                k = 80 * self.RATE
                hay[k : k + self.cue.size + half] = 0
                hay[k : k + self.cue.size] += self.cue
                hay[k + half : k + half + self.cue.size] -= inverted_level * self.cue
                matches, _ = match.find_cue(hay, self.cue, self.RATE, thresh=0.7)
                self.assertEqual([x.start for x in matches], [30.0, start])

    def test_finds_a_cue_at_either_end_of_the_file(self) -> None:
        self.hay[: self.cue.size] = self.cue
        self.hay[-self.cue.size :] = self.cue
        matches, _ = match.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [0.0, 30.0, 80.0, 118.0])

    def test_a_partial_cue_scores_lower_than_a_whole_one(self) -> None:
        self.hay[80 * self.RATE + self.RATE : 80 * self.RATE + self.cue.size] = 0  # second half gone
        matches, best_miss = match.find_cue(self.hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [30.0])
        self.assertGreater(best_miss, 0.5)

    def test_digital_silence_scores_zero_not_nan(self) -> None:
        hay = np.zeros(10 * self.RATE)
        hay[5 * self.RATE : 5 * self.RATE + self.cue.size] = self.cue
        matches, best_miss = match.find_cue(hay, self.cue, self.RATE, thresh=0.8)
        self.assertEqual([x.start for x in matches], [5.0])
        self.assertFalse(np.isnan(best_miss))


class FindWholeTest(unittest.TestCase):
    """A 20 s clip, all of which must be there: what it matches is cut whole."""

    RATE = 1000

    def setUp(self) -> None:
        self.rng = np.random.default_rng(40)
        self.clip = 1000 * self.rng.standard_normal(20 * self.RATE)
        self.hay = 1000 * self.rng.standard_normal(120 * self.RATE)
        self.at = 50 * self.RATE
        self.put(self.clip)

    def put(self, audio: np.ndarray) -> None:
        self.hay[self.at : self.at + audio.size] = audio

    def starts(self) -> list[float]:
        return [x.start for x in match.find_whole(self.hay, self.clip, self.RATE, 0.8)[0]]

    def test_finds_a_whole_copy_re_encoded_or_inverted(self) -> None:
        self.assertEqual(self.starts(), [50.0])
        self.put(-0.5 * self.clip + 100 * self.rng.standard_normal(self.clip.size))
        self.assertEqual(self.starts(), [50.0])

    def test_a_shorter_version_followed_by_show_is_not_the_clip(self) -> None:
        # 17 s of it scores over 0.8 as a whole, and would cut 3 s of show.
        self.hay[self.at + 17 * self.RATE : self.at + self.clip.size] = 1000 * self.rng.standard_normal(3 * self.RATE)
        self.assertEqual(len(match.find_cue(self.hay, self.clip, self.RATE, 0.8)[0]), 1)
        matches, best_miss = match.find_whole(self.hay, self.clip, self.RATE, 0.8)
        self.assertEqual(matches, [])
        self.assertGreater(best_miss, 0.8)

    def test_half_a_second_that_differs_anywhere_is_enough_to_refuse_it(self) -> None:
        for at_s in (0.0, 9.5, 19.5):
            with self.subTest(at_s=at_s):
                self.put(self.clip)
                k = self.at + round(at_s * self.RATE)
                self.hay[k : k + self.RATE // 2] = 1000 * self.rng.standard_normal(self.RATE // 2)
                self.assertEqual(self.starts(), [])

    def test_a_pause_need_only_be_quiet_in_both(self) -> None:
        # Room tone and codec noise differ, and don't correlate.
        pause = slice(8 * self.RATE, 10 * self.RATE)
        self.clip[pause] = 5 * self.rng.standard_normal(2 * self.RATE)
        copy = self.clip.copy()
        copy[pause] = 5 * self.rng.standard_normal(2 * self.RATE)
        self.put(copy)
        self.assertEqual(self.starts(), [50.0])
        copy[pause] = 1000 * self.rng.standard_normal(2 * self.RATE)  # someone talks there
        self.put(copy)
        self.assertEqual(self.starts(), [])


class SimilarityTest(unittest.TestCase):
    RATE = 1000

    def setUp(self) -> None:
        rng = np.random.default_rng(2)
        self.cue = 300 * rng.standard_normal(self.RATE)
        self.hay = 3000 * rng.standard_normal(20 * self.RATE)
        self.hay[5 * self.RATE : 6 * self.RATE] = self.cue

    def test_one_score_per_lag_and_a_cue_scores_one_at_its_position(self) -> None:
        score = match.similarity(self.hay, self.cue)
        self.assertEqual(score.size, self.hay.size - self.cue.size + 1)
        self.assertAlmostEqual(score[5 * self.RATE], 1.0, places=6)
        self.assertEqual(int(np.argmax(score)), 5 * self.RATE)
        self.assertLess(np.abs(np.delete(score, 5 * self.RATE)).max(), 0.5)

    def test_inverted_audio_scores_the_same_and_correlation_keeps_the_sign(self) -> None:
        np.testing.assert_array_equal(match.similarity(-self.hay, self.cue), match.similarity(self.hay, self.cue))
        self.assertAlmostEqual(match.correlation(-self.hay, self.cue)[5 * self.RATE], -1.0, places=6)

    def test_near_silent_windows_score_zero_not_nan(self) -> None:
        hay = np.zeros(10 * self.RATE)
        hay[5 * self.RATE : 6 * self.RATE] = self.cue
        score = match.similarity(hay, self.cue)
        self.assertFalse(np.isnan(score).any())
        self.assertEqual(score[0], 0.0)
        self.assertAlmostEqual(score[5 * self.RATE], 1.0, places=6)

    def test_chunked_scores_match_unchunked_across_boundaries(self) -> None:
        whole = match.similarity(self.hay, self.cue, chunk=10**9)
        # chunks of 5.5 s put a boundary inside the cue; 0.3 s is shorter than the
        # cue itself
        for chunk in (5500, 300):
            chunked = match.similarity(self.hay, self.cue, chunk=chunk)
            self.assertEqual(chunked.shape, whole.shape)
            np.testing.assert_allclose(chunked, whole, atol=1e-5)

    def test_scores_are_float32_and_int16_audio_works(self) -> None:
        score = match.similarity(self.hay.astype(np.int16), self.cue.astype(np.int16))
        self.assertEqual(score.dtype, np.float32)
        self.assertGreater(score[5 * self.RATE], 0.999)

    def test_hay_shorter_than_cue_gives_no_scores(self) -> None:
        self.assertEqual(match.similarity(self.cue[:10], self.cue).size, 0)


class PoolMaxTest(unittest.TestCase):
    def test_max_and_its_exact_position_per_block(self) -> None:
        score = np.array([0.1, 0.9, 0.2, 0.3, 0.8, 0.4, 0.5], dtype=np.float32)
        values, positions = match.pool_max(score, 3)
        np.testing.assert_allclose(values, [0.9, 0.8, 0.5])
        self.assertEqual(positions.tolist(), [1, 4, 6])

    def test_exact_multiple_and_empty(self) -> None:
        values, positions = match.pool_max(np.array([0.2, 0.1, 0.3, 0.4], dtype=np.float32), 2)
        self.assertEqual(positions.tolist(), [0, 3])
        values, positions = match.pool_max(np.zeros(0, dtype=np.float32), 2)
        self.assertEqual((values.size, positions.size), (0, 0))


class FarQuarterTest(unittest.TestCase):
    def test_begin_keeps_its_last_quarter_and_end_its_first(self) -> None:
        cue = np.arange(8.0)
        sub, offset = match.far_quarter("begin", cue)
        self.assertEqual((sub.tolist(), offset), ([6.0, 7.0], 6))
        sub, offset = match.far_quarter("end", cue)
        self.assertEqual((sub.tolist(), offset), ([0.0, 1.0], 0))


if __name__ == "__main__":
    unittest.main()
