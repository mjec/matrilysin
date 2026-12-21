"""Tests for matrilysin.net: fetching a feed and downloading an episode, with
the network patched out.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import contextlib
import gc
import http.client
import http.server
import importlib.metadata
import itertools
import os
import tempfile
import threading
import unittest
import urllib.error
import warnings
from collections.abc import Generator
from unittest import mock

from matrilysin import net


class Redirector(http.server.BaseHTTPRequestHandler):
    """/to-SCHEME redirects to SCHEME://127.0.0.1:1/ep.mp3, except /to-here,
    which redirects to /ep.mp3, which is an episode."""

    def do_GET(self) -> None:
        if self.path == "/ep.mp3":
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        scheme = self.path.removeprefix("/to-")
        self.send_response(302)
        self.send_header("Location", "/ep.mp3" if scheme == "here" else f"{scheme}://127.0.0.1:1/ep.mp3")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


class UserAgentTest(unittest.TestCase):
    def test_names_the_installed_version(self) -> None:
        self.assertEqual(net.USER_AGENT, f"matrilysin/{importlib.metadata.version('matrilysin')}")


class RedirectTest(unittest.TestCase):
    def setUp(self) -> None:
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirector)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_address[1]}"
        self.dir = tempfile.mkdtemp()
        self.dest = os.path.join(self.dir, "ep.mp3")

    def test_follows_a_redirect_to_http(self) -> None:
        net.download(f"{self.base}/to-here", self.dest)
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), b"ok")

    @contextlib.contextmanager
    def closes_what_it_opens(self) -> Generator[None]:
        """A refused redirect's HTTPError holds the response open: Python 3.14
        warns if it's left for the garbage collector to close."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            yield
            gc.collect()
        self.assertEqual([str(w.message) for w in caught], [])

    def test_refuses_a_redirect_to_any_other_scheme(self) -> None:
        # urllib refuses file:// itself, but follows a redirect to ftp:// too.
        with self.closes_what_it_opens():
            for scheme in ("ftp", "file"):
                with self.subTest(scheme), self.assertRaisesRegex(net.DownloadError, "302.*(refused|not allowed)"):
                    net.download(f"{self.base}/to-{scheme}", self.dest)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_refused_feed_raises_its_http_error_closed(self) -> None:
        with self.closes_what_it_opens(), self.assertRaisesRegex(urllib.error.HTTPError, "refused"):
            net.fetch_feed(f"{self.base}/to-ftp")


class FakeResponse:
    """An HTTP response: chunks of body, then error (if any) instead of the end."""

    def __init__(self, chunks: list[bytes], length: int | None = None, error: Exception | None = None) -> None:
        self.chunks = iter(chunks)
        self.length = length
        self.error = error
        self.reads = 0

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def read1(self, _n: int = -1) -> bytes:
        self.reads += 1
        chunk = next(self.chunks, b"")
        if not chunk and self.error:
            raise self.error
        return chunk


class DownloadTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        self.dest = os.path.join(self.dir, "ep.mp3")

    def test_an_invalid_url_fails_as_a_download(self) -> None:
        # http.client.InvalidURL is not an OSError, and stopped every show. It
        # fails the same way every time, so it's final.
        with self.assertRaisesRegex(net.UnfetchableError, "nonnumeric port"):
            net.download("http://cdn.example:abc/ep.mp3", self.dest)
        self.assertEqual(os.listdir(self.dir), [])

    def download(
        self,
        response: FakeResponse,
        max_bytes: int = net.MAX_EPISODE_BYTES,
        deadline_s: float = net.DOWNLOAD_DEADLINE_S,
    ) -> None:
        with mock.patch.object(net.OPENER, "open", return_value=response):
            net.download("https://cdn.example/ep.mp3", self.dest, max_bytes=max_bytes, deadline_s=deadline_s)

    def test_only_http_and_https(self) -> None:
        # parse_feed drops other enclosures; this is the same rule, at the door.
        for url in ("file:///etc/passwd", "ftp://cdn.example/ep.mp3", "data:,x"):
            with self.subTest(url), self.assertRaisesRegex(net.UnfetchableError, "http or https"):
                net.download(url, self.dest)
        self.assertEqual(os.listdir(self.dir), [])

    def test_writes_the_body(self) -> None:
        self.download(FakeResponse([b"ab", b"cd"], length=4))
        with open(self.dest, "rb") as f:
            self.assertEqual(f.read(), b"abcd")

    def test_a_truncated_response_fails_as_a_download_and_leaves_nothing(self) -> None:
        with self.assertRaises(net.DownloadError):
            self.download(FakeResponse([b"half"], length=8, error=http.client.IncompleteRead(b"half")))
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_body_shorter_than_declared_fails_for_next_run(self) -> None:
        # A truncated MP3 still decodes, with warnings: it would be served
        # cut short.
        with self.assertRaisesRegex(net.DownloadError, "4 of 8 bytes"):
            self.download(FakeResponse([b"half"], length=8))
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_declared_length_past_the_cap_is_refused_unread(self) -> None:
        response = FakeResponse([b"x"], length=net.MAX_EPISODE_BYTES + 1)
        with self.assertRaises(net.TooLargeError):
            self.download(response)
        self.assertEqual(response.reads, 0)
        self.assertEqual(os.listdir(self.dir), [])

    def test_a_body_past_the_cap_is_refused(self) -> None:
        with self.assertRaises(net.TooLargeError):
            self.download(FakeResponse([b"abc", b"def", b"ghi"]), max_bytes=5)
        self.assertEqual(os.listdir(self.dir), [])

    def test_no_socket_operation_waits_past_the_deadline(self) -> None:
        for deadline_s, want in ((60, 60), (30 * 60, net.SOCKET_TIMEOUT_S)):
            with mock.patch.object(net.OPENER, "open", return_value=FakeResponse([b"a"])) as opened:
                net.download("https://cdn.example/ep.mp3", self.dest, deadline_s=deadline_s)
            self.assertEqual(opened.call_args.kwargs["timeout"], want)

    def test_a_download_past_its_deadline_fails_for_next_run(self) -> None:
        # A server sending a byte now and then never trips the socket timeout.
        clock = itertools.count(0, 50)
        with (
            mock.patch.object(net.time, "monotonic", lambda: next(clock)),
            self.assertRaisesRegex(net.DownloadError, "deadline"),
        ):
            self.download(FakeResponse([b"a"] * 10), deadline_s=100)
        self.assertEqual(os.listdir(self.dir), [])
