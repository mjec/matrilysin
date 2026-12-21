"""Smoke tests for cover.py against a real ffmpeg: covers drawn from generated
images, and what's in them by pixel. Like test_audio, these fail without
ffmpeg.

Run from the repository root:
    uv run python -m unittest discover -s smoke -t . -v
"""

import os
import shutil
import tempfile
import unittest

import numpy as np
import numpy.typing as npt

from matrilysin import audio, config, cover

RED, GREEN, WHITE = (255, 0, 0), (0, 255, 0), (255, 255, 255)
SLACK = 12  # of 255: JPEG is lossy


class CoverSmokeTest(unittest.TestCase):
    def setUp(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not on PATH; the smoke tests need it")
        self.tmp = tempfile.mkdtemp(prefix="matrilysin-smoke-")
        self.addCleanup(shutil.rmtree, self.tmp)

    def image(self, color: str, size: str, ext: str = "png") -> bytes:
        path = os.path.join(self.tmp, f"image.{ext}")
        source = f"color={color}:s={size},format=rgba"
        audio.ffmpeg("-f", "lavfi", "-i", source, "-frames:v", "1", "-update", "1", path, context="image")
        with open(path, "rb") as f:
            return f.read()

    def pixels(self, jpeg: bytes) -> npt.NDArray[np.uint8]:
        """jpeg as rows of RGB pixels."""
        self.assertEqual(jpeg[:3], b"\xff\xd8\xff")
        path = os.path.join(self.tmp, "cover.jpg")
        with open(path, "wb") as f:
            f.write(jpeg)
        size = audio.run(
            "ffprobe",
            ["-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0"],
            [path],
            "size",
            None,
        )
        width, height = map(int, size.split(b","))
        raw = audio.ffmpeg("-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:", context="pixels")
        return np.frombuffer(raw, np.uint8).reshape(height, width, 3)

    def assert_pixel(self, image: npt.NDArray[np.uint8], x: float, y: float, want: tuple[int, int, int]) -> None:
        """The pixel at x, y, as fractions of the image's width and height."""
        height, width, _ = image.shape
        got = image[int(y * height), int(x * width)]
        self.assertLessEqual(int(np.abs(got.astype(int) - want).max()), SLACK, f"{got} at {x}, {y}, not {want}")

    def test_the_overlay_goes_in_the_bottom_right_corner(self) -> None:
        for ext in ("png", "jpg"):
            with self.subTest(ext):
                image = self.pixels(cover.render(self.image("red", "1400x1400", ext), self.image("lime", "300x300")))
                self.assertEqual(image.shape, (1400, 1400, 3))
                self.assert_pixel(image, 0.8, 0.8, GREEN)
                for x, y in ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.5, 0.8), (0.995, 0.995)):
                    self.assert_pixel(image, x, y, RED)

    def test_the_art_shows_through_a_transparent_overlay(self) -> None:
        image = self.pixels(cover.render(self.image("red", "1400x1400"), self.image("lime@0", "300x300")))
        self.assert_pixel(image, 0.8, 0.8, RED)

    def test_a_backdrop_goes_behind_the_overlay_and_nowhere_else(self) -> None:
        # A dark badge on a dark cover is lost: a pale disc keeps it seen.
        art, clear = self.image("black", "1400x1400"), self.image("lime@0", "300x300")
        image = self.pixels(cover.render(art, clear, backdrop=True))
        for x, y in ((0.1, 0.1), (0.5, 0.8), (0.995, 0.995), (0.62, 0.62)):  # (0.62, 0.62): outside the disc
            self.assert_pixel(image, x, y, (0, 0, 0))
        self.assertGreater(int(image[int(0.8 * 1400), int(0.8 * 1400)].min()), 200)  # nearly white

    def test_an_overlay_alone_needs_no_backdrop(self) -> None:
        overlay = self.image("lime", "400x200")
        self.assertEqual(cover.render(None, overlay, backdrop=True), cover.render(None, overlay))

    def test_transparent_art_goes_on_white(self) -> None:
        # Apple Podcasts takes no transparency, and JPEG has none.
        image = self.pixels(cover.render(self.image("red@0", "1400x1400"), None))
        self.assert_pixel(image, 0.5, 0.5, WHITE)

    def test_an_overlay_alone_is_the_whole_cover_on_white(self) -> None:
        image = self.pixels(cover.render(None, self.image("lime", "400x200")))
        self.assertEqual(image.shape, (cover.MIN_SIDE, cover.MIN_SIDE, 3))
        self.assert_pixel(image, 0.5, 0.5, GREEN)
        self.assert_pixel(image, 0.02, 0.5, GREEN)
        self.assert_pixel(image, 0.5, 0.1, WHITE)

    def test_odd_tiny_and_huge_art_draw_at_apples_sizes(self) -> None:
        for size, want in (("1401x1399", (1399, 1401)), ("1x1", (1400, 1400)), ("4000x4000", (3000, 3000))):
            with self.subTest(size):
                image = self.pixels(cover.render(self.image("red", size), self.image("lime", "300x300"), backdrop=True))
                self.assertEqual(image.shape, (*want, 3))
                self.assert_pixel(image, 0.1, 0.1, RED)
                self.assert_pixel(image, 0.8, 0.8, GREEN)

    def test_the_built_in_overlay_draws(self) -> None:
        with open(config.OVERLAYS["matrilysin"], "rb") as f:
            overlay = f.read()
        self.assertEqual(self.pixels(cover.render(None, overlay)).shape, (2185, 2185, 3))

    def test_anything_but_a_png_or_jpeg_of_bounded_size_is_refused(self) -> None:
        svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>'
        playlist = b"#EXTM3U\n#EXTINF:1,\nhttp://127.0.0.1:1/x.ts\n"
        for name, art in (
            ("svg", svg),
            ("playlist", playlist),
            ("web page", b"<!doctype html><p>Not found"),
            ("empty", b""),
            ("too many pixels", self.image("red", "8000x8000")),
            ("too many to decode", self.image("red", "5990x5990")),
        ):
            with self.subTest(name), self.assertRaises(RuntimeError):
                cover.render(art, None)


if __name__ == "__main__":
    unittest.main()
