"""Fetch a feed, or download an episode, from a URL a feed gave us.

Whoever controls a feed controls the URLs in it, so a download is held to the
rules fetch needs to run unattended: http or https only, at the start and
after every redirect (urllib follows a redirect to ftp:// too), within a
size cap and a deadline, and all of it. trial uses it as well, so there's one
way in.
"""

import contextlib
import http.client
import importlib.metadata
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import IO, Any, BinaryIO, override

from matrilysin.feed import ENCLOSURE_SCHEMES, MAX_FEED_BYTES

USER_AGENT = f"matrilysin/{importlib.metadata.version('matrilysin')}"
FEED_TIMEOUT_S = 60
# Per socket operation, so a server trickling bytes never trips it: hence the
# deadline.
SOCKET_TIMEOUT_S = 300
# The defaults; fetch takes its own from config.toml's [fetch].
MAX_EPISODE_BYTES = 1024**3  # 6 hours at 320 kbit/s is ~860 MB
DOWNLOAD_DEADLINE_S = 30 * 60
DOWNLOAD_CHUNK = 1024 * 1024


class Redirects(urllib.request.HTTPRedirectHandler):
    """urllib's redirects, but only to http or https."""

    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        scheme = urllib.parse.urlparse(newurl).scheme
        if scheme not in ENCLOSURE_SCHEMES:
            raise urllib.error.HTTPError(newurl, code, f"redirect to a {scheme} URL refused", headers, fp)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# build_opener leaves out its own HTTPRedirectHandler when given a subclass.
OPENER = urllib.request.build_opener(Redirects)


def fetch_feed(url: str) -> bytes:
    """The feed at url: config.toml's, so any scheme urllib takes. One byte over
    MAX_FEED_BYTES, at most, which is enough for parse_feed to refuse it."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with OPENER.open(req, timeout=FEED_TIMEOUT_S) as r:
            return r.read(MAX_FEED_BYTES + 1)
    except urllib.error.HTTPError as err:
        err.close()  # it holds the response open, and the caller may keep it
        raise


class DownloadError(Exception):
    """A download that failed, to try again later."""


class UnfetchableError(DownloadError):
    """A download that would fail the same way every time."""


class TooLargeError(UnfetchableError):
    """A download past the size cap: no episode is that large."""


def download(
    url: str, dest: str, *, max_bytes: int = MAX_EPISODE_BYTES, deadline_s: float = DOWNLOAD_DEADLINE_S
) -> None:
    """Download url to dest, or raise DownloadError and leave nothing.

    A URL that isn't http or https, or that urllib can't use
    (http.client.InvalidURL, or ValueError), raises UnfetchableError, as does a
    download past max_bytes (TooLargeError). Anything else is DownloadError, to
    try again: not only OSError, but a cut-off response
    (http.client.IncompleteRead), or deadline_s passing.
    """
    scheme = urllib.parse.urlparse(url).scheme
    if scheme not in ENCLOSURE_SCHEMES:
        raise UnfetchableError(f"{scheme or 'no'} scheme, not http or https: {url}")
    part = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with OPENER.open(req, timeout=min(SOCKET_TIMEOUT_S, deadline_s)) as r, open(part, "wb") as f:
            copy_capped(r, f, max_bytes, deadline_s)
    except (OSError, http.client.HTTPException, ValueError, DownloadError) as err:
        if isinstance(err, urllib.error.HTTPError):
            err.close()  # it holds the response open, and stays as __cause__
        with contextlib.suppress(FileNotFoundError):
            os.remove(part)
        if isinstance(err, DownloadError):
            raise
        named = f"{type(err).__name__}: {err}"
        if isinstance(err, (http.client.InvalidURL, ValueError)):
            raise UnfetchableError(named) from err
        raise DownloadError(named) from err
    os.replace(part, dest)


def copy_capped(r: Any, f: BinaryIO, max_bytes: int, deadline_s: float) -> None:
    """Copy response r to f, within max_bytes and deadline_s,
    and all of it: a truncated MP3 still decodes, so it would be served short.
    read1, not read: read(n) waits for all n bytes, so a trickle would hold it
    far past the deadline."""
    declared: int | None = r.length  # what's left to read, so take it first
    if declared is not None and declared > max_bytes:
        raise TooLargeError(f"{declared} bytes declared, over the {max_bytes} allowed")
    deadline = time.monotonic() + deadline_s
    size = 0
    while chunk := r.read1(DOWNLOAD_CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise TooLargeError(f"over the {max_bytes} bytes allowed")
        f.write(chunk)
        if time.monotonic() > deadline:
            raise DownloadError(f"past the {deadline_s:g} s deadline, {size} bytes in")
    if declared is not None and size < declared:
        raise DownloadError(f"cut off at {size} of {declared} bytes")
