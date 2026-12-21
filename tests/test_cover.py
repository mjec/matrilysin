"""Tests for cover.py with the network and subprocess.run patched out.
smoke/test_cover.py draws covers for real.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from matrilysin import audio, cover, net


class FileNameTest(unittest.TestCase):
    def test_differs_with_either_image_and_which_is_which(self) -> None:
        # Apps cache a cover by its URL, so a new cover needs a new name.
        made_from = [(b"a", b"b"), (b"b", b"a"), (b"a", None), (None, b"a"), (b"ab", None), (b"a", b"c")]
        names = {cover.file_name(art, overlay) for art, overlay in made_from}
        names.add(cover.file_name(b"a", b"b", backdrop=True))
        self.assertEqual(len(names), len(made_from) + 1)
        self.assertEqual(cover.file_name(b"a", b"b"), cover.file_name(b"a", b"b"))
        for name in names:
            self.assertRegex(name, r"^cover-[0-9a-f]{16}\.jpg$")


class CoverSizeTest(unittest.TestCase):
    def test_apples_sizes_stay_as_they_are(self) -> None:
        for size in ((1400, 1400), (3000, 3000), (2000, 1800)):
            self.assertEqual(cover.cover_size(*size), size)

    def test_art_is_scaled_into_apples_sizes_keeping_its_shape(self) -> None:
        # Apple Podcasts takes 1400 to 3000 pixels: a small cover is scaled up
        # rather than refused, or its show would go without the overlay.
        for size, want in (
            ((6000, 6000), (3000, 3000)),
            ((4000, 1000), (3000, 750)),
            ((1, 1), (1400, 1400)),
            ((600, 300), (1400, 700)),
        ):
            self.assertEqual(cover.cover_size(*size), want, size)

    def test_art_too_thin_to_draw_on_is_refused(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "4000 x 10"):
            cover.cover_size(4000, 10)


class RenderTest(unittest.TestCase):
    """What render asks of ffprobe and ffmpeg."""

    def render(self, width: int, height: int, art: bytes | None = b"art") -> list[list[str]]:
        size = json.dumps({"streams": [{"width": width, "height": height}]}).encode()

        def run(args: list[str], **_: object) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(args, 0, size if args[0] == "ffprobe" else b"jpeg", b"")

        ran = mock.Mock(side_effect=run)
        with mock.patch.object(audio.subprocess, "run", ran):
            self.assertEqual(cover.render(art, b"overlay"), b"jpeg")
        self.assertTrue(all(c.kwargs["timeout"] for c in ran.call_args_list))
        return [c.args[0] for c in ran.call_args_list]

    def test_reads_every_image_confined_to_png_and_jpeg_files_of_bounded_size(self) -> None:
        # Upstream chose the art: an SVG, a playlist or a decompression bomb
        # must get no further than the probe.
        for args in self.render(1400, 1400):
            inputs = args.count("-i") if args[0] == "ffmpeg" else 1
            images = inputs - args.count("lavfi")
            self.assertGreaterEqual(images, 1)
            for flag, value in (
                ("-format_whitelist", "jpeg_pipe,png_pipe"),
                ("-protocol_whitelist", "file"),
                ("-max_pixels", str(cover.MAX_PIXELS)),
            ):
                got = [args[i + 1] for i, a in enumerate(args) if a == flag]
                self.assertEqual(got, [value] * images, (args[0], flag))

    def test_an_image_past_max_art_pixels_is_refused_before_decoding(self) -> None:
        # ffmpeg's -max_pixels stops a decoder that would go past it, but the
        # probe passes images a little short of it that then fail to decode.
        with self.assertRaisesRegex(RuntimeError, "not a PNG or JPEG of at most"):
            self.render(5001, 5000)

    def test_an_image_ffprobe_finds_no_size_for_is_refused(self) -> None:
        # How ffprobe reports one past -max_pixels, exiting 0.
        with self.assertRaisesRegex(RuntimeError, "not a PNG or JPEG"):
            self.render(0, 0)


class UpstreamArtTest(unittest.TestCase):
    URL = "https://cdn.example/art.jpg"

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.body = b"one"
        self.unreachable = False
        self.download = mock.Mock(side_effect=self.fake_download)
        patcher = mock.patch.object(cover, "download", self.download)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_download(self, _url: str, dest: str, **_limits: float) -> None:
        if self.unreachable:
            raise net.DownloadError("HTTP Error 503")
        with open(dest, "wb") as f:
            f.write(self.body)

    def age(self) -> None:
        """Make what's kept old enough to look at again."""
        for name in os.listdir(self.dir):
            path = os.path.join(self.dir, name)
            t = os.path.getmtime(path) - cover.REFRESH_S - 1
            os.utime(path, (t, t))

    def test_downloads_within_a_size_and_deadline(self) -> None:
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"one")
        self.assertEqual(
            self.download.call_args.kwargs, {"max_bytes": cover.MAX_ART_BYTES, "deadline_s": cover.ART_DEADLINE_S}
        )

    def test_keeps_it_and_looks_again_after_a_day(self) -> None:
        cover.upstream_art(self.URL, self.dir)
        self.body = b"two"
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"one")
        self.age()
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"two")

    def test_a_new_url_is_downloaded_at_once_and_the_old_ones_art_goes(self) -> None:
        cover.upstream_art(self.URL, self.dir)
        self.body = b"two"
        self.assertEqual(cover.upstream_art(self.URL + "?v=2", self.dir), b"two")
        self.assertEqual(len(os.listdir(self.dir)), 1)

    def test_what_it_has_outlives_a_failed_download(self) -> None:
        cover.upstream_art(self.URL, self.dir)
        self.age()
        self.unreachable = True
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"one")

    def test_with_nothing_kept_a_failed_download_is_an_error(self) -> None:
        self.unreachable = True
        with self.assertRaises(net.DownloadError):
            cover.upstream_art(self.URL, self.dir)

    def test_a_failed_download_waits_a_day_like_one_that_worked(self) -> None:
        # A dead art host costs a minute a try, each show, each run.
        cover.upstream_art(self.URL, self.dir)
        self.age()
        self.unreachable = True
        cover.upstream_art(self.URL, self.dir)
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"one")
        self.assertEqual(self.download.call_count, 2)

    def test_with_nothing_kept_a_failed_download_still_waits_a_day(self) -> None:
        self.unreachable = True
        for _ in range(2):
            with self.assertRaisesRegex(net.DownloadError, "HTTP Error 503"):
                cover.upstream_art(self.URL, self.dir)
        self.assertEqual(self.download.call_count, 1)
        self.age()
        self.unreachable = False
        self.assertEqual(cover.upstream_art(self.URL, self.dir), b"one")
        self.assertEqual(self.download.call_count, 2)
        self.assertEqual(len(os.listdir(self.dir)), 1)  # what it noted of the failure is gone


if __name__ == "__main__":
    unittest.main()
