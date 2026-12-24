"""Tests for repeats: finding audio that plays more than once across episodes.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import contextlib
import io
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from matrilysin import audio, match, repeats
from matrilysin.match import RATE


def noise(rng: np.random.Generator, seconds: float, level: float = 1000) -> np.ndarray:
    return level * rng.standard_normal(round(seconds * RATE))


class Episodes:
    """Episodes of show audio that never repeats, to put repeats in."""

    def __init__(self, names: str, seconds: float = 60) -> None:
        self.rng = np.random.default_rng(50)
        self.audio = {name: noise(self.rng, seconds) for name in names}

    def put(self, name: str, at: float, sound: np.ndarray) -> None:
        k = round(at * RATE)
        self.audio[name][k : k + sound.size] = sound

    def find(self, min_length: float = 5, max_length: float = 120) -> repeats.Found:
        return repeats.find_repeats(list(self.audio), self.audio.__getitem__, min_length, max_length)


def places(r: repeats.Repeat) -> list[tuple[str, int]]:
    return [(p.file, round(p.start)) for p in r.places]


class FindRepeatsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.eps = Episodes("abc")
        self.ad = noise(self.eps.rng, 12)

    def assert_within(self, clip: match.Audio, sound: np.ndarray, slack_s: float) -> None:
        """clip is sound less at most slack_s, with nothing from either side."""
        score = match.similarity(sound, clip)
        self.assertGreater(float(score.max()), 0.95)
        self.assertGreater(clip.size, sound.size - slack_s * RATE)

    def test_one_clip_for_an_ad_in_several_episodes_and_where_it_plays(self) -> None:
        for name, at in (("a", 10.0), ("b", 33.337), ("c", 0.0)):
            self.eps.put(name, at, self.ad)
        found = self.eps.find()
        self.assertEqual(len(found.repeats), 1)
        r = found.repeats[0]
        self.assertEqual(places(r), [("a", 10), ("b", 33), ("c", 0)])
        self.assert_within(r.clip, self.ad, 0.5)
        for p in r.places:
            self.assertGreater(p.score or 0, 0.99)

    def test_twice_in_one_episode_counts(self) -> None:
        self.eps.put("b", 5, self.ad)
        self.eps.put("b", 40, self.ad)
        self.assertEqual([places(r) for r in self.eps.find().repeats], [[("b", 5), ("b", 40)]])

    def test_copies_may_be_quieter_inverted_or_noisier(self) -> None:
        self.eps.put("a", 10, self.ad)
        self.eps.put("b", 20, -0.3 * self.ad + noise(self.eps.rng, 12, 30))
        self.assertEqual([places(r) for r in self.eps.find().repeats], [[("a", 10), ("b", 20)]])

    def test_ads_that_play_apart_are_apart(self) -> None:
        other = noise(self.eps.rng, 9)
        for name, at, sound in (("a", 5, self.ad), ("a", 17, other), ("b", 30, self.ad), ("c", 40, other)):
            self.eps.put(name, at, sound)
        found = self.eps.find()
        self.assertCountEqual([places(r) for r in found.repeats], [[("a", 5), ("b", 30)], [("a", 17), ("c", 40)]])
        for r in found.repeats:
            self.assert_within(r.clip, self.ad if places(r)[0] == ("a", 5) else other, 0.5)

    def test_a_short_pause_does_not_split_an_ad(self) -> None:
        self.ad[4 * RATE : round(4.5 * RATE)] = 0
        self.eps.put("a", 10, self.ad)
        self.eps.put("b", 20, self.ad)
        found = self.eps.find()
        self.assertEqual(len(found.repeats), 1)
        self.assert_within(found.repeats[0].clip, self.ad, 0.5)

    def test_shorter_and_longer_repeats_than_asked_for_get_no_clip(self) -> None:
        self.eps.put("a", 10, self.ad)
        self.eps.put("b", 20, self.ad)
        self.assertEqual(self.eps.find(min_length=15).repeats, [])
        found = self.eps.find(max_length=10)
        self.assertEqual(found.repeats, [])
        self.assertEqual([(x.file, round(x.start)) for x in found.too_long], [("a", 10)])

    def test_nothing_repeats_in_show_audio_or_silence(self) -> None:
        for name in "abc":
            self.eps.put(name, 20, np.zeros(10 * RATE))
        self.assertEqual(self.eps.find(), repeats.Found([], [], []))

    def test_each_version_of_a_sound_gets_a_clip(self) -> None:
        """Two versions, alike to the ear but not in waveform, are one group."""
        spans = [repeats.Span(f, at, at + 12) for f, at in (("a", 5), ("b", 5), ("a", 30), ("b", 30))]
        other = noise(self.eps.rng, 12)
        for x in spans:
            self.eps.put(x.file, x.start, self.ad if x in spans[:2] else other)
        made, left = repeats.clip_versions(self.eps.audio.__getitem__, spans, 5)
        self.assertCountEqual([places(r) for r in made], [[("a", 5), ("b", 5)], [("a", 30), ("b", 30)]])
        self.assertEqual(left, [])

    def test_a_copy_no_clip_matches_is_listed_as_no_match(self) -> None:
        spans = [repeats.Span(f, at, at + 12) for f, at in (("a", 5), ("b", 5), ("c", 30))]
        for x in spans[:2]:
            self.eps.put(x.file, x.start, self.ad)
        made, _ = repeats.clip_versions(self.eps.audio.__getitem__, spans, 5)
        self.assertEqual(len(made), 1)
        self.assertEqual([p.file for p in made[0].places if p.score is None], ["c"])

    def test_the_clip_passes_as_an_ad_wherever_it_plays(self) -> None:
        self.eps.put("a", 10, self.ad)
        self.eps.put("b", 20, self.ad)
        clip = self.eps.find().repeats[0].clip
        for name in "ab":
            matches, _ = match.find_whole(self.eps.audio[name], clip, RATE, 0.8)
            self.assertEqual(len(matches), 1)


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.eps_dir, self.out = os.path.join(tmp.name, "eps"), os.path.join(tmp.name, "out")
        os.mkdir(self.eps_dir)
        eps = Episodes("ab")
        ad = noise(eps.rng, 12)
        eps.put("a", 10, ad)
        eps.put("b", 20, ad)
        for name in eps.audio:
            with open(os.path.join(self.eps_dir, f"{name}.mp3"), "w"):
                pass

        def decode(path: str, **_: object) -> np.ndarray:
            return eps.audio[os.path.basename(path)[0]].astype(np.int16)

        patch = mock.patch.object(audio, "decode", side_effect=decode)
        self.decode = patch.start()
        self.addCleanup(patch.stop)
        mock.patch("shutil.which", return_value="ffmpeg").start()
        self.addCleanup(mock.patch.stopall)

    def run_main(self, *args: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            repeats.main(["--dir", self.eps_dir, "-o", self.out, *args])
        return out.getvalue()

    def test_writes_a_clip_named_for_where_it_is_from_and_lists_its_places(self) -> None:
        text = self.run_main()
        names = os.listdir(self.out)
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r"^[ab]@00-(10|20)-12s\.wav$")
        self.assertRegex(text, rf"{names[0]}: 11\.\d s, 2 places in 2 episodes")
        self.assertRegex(text, r"a\.mp3: 0:10\.\d\d 1\.00")
        self.assertRegex(text, r"b\.mp3: 0:20\.\d\d 1\.00")

    def test_episodes_are_decoded_only_as_episode_formats(self) -> None:
        self.run_main()
        for call in self.decode.call_args_list:
            self.assertEqual(call.kwargs["formats"], audio.EPISODE_FORMATS)

    def test_never_mixes_its_clips_with_what_is_there(self) -> None:
        os.mkdir(self.out)
        with open(os.path.join(self.out, "old.wav"), "w"):
            pass
        with self.assertRaisesRegex(SystemExit, "not empty"):
            self.run_main()
        self.decode.assert_not_called()

    def test_needs_an_episode_to_look_in(self) -> None:
        with self.assertRaisesRegex(SystemExit, "no episodes"):
            repeats.main(["--dir", self.out, "-o", self.out])


if __name__ == "__main__":
    unittest.main()
