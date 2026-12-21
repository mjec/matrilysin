"""The cover fetch serves for a show: upstream's, or an image of our own in its
place, with an overlay in its corner. config.toml's feed_image and feed_overlay.

render draws it with ffmpeg, as a JPEG with no transparency, which Apple
Podcasts doesn't take. An overlay with nothing beneath it, for a show with no
cover, is the whole cover. An overlay may go on a backdrop, a pale disc, so
it's seen on a cover of any colour: matrilysin's logo is dark, and would be
lost on a dark cover.

Upstream's art is untrusted, so it's held to what an episode is: downloaded over
http or https only, within a size and a deadline, and read as a local PNG or JPEG
and nothing else, of a bounded number of pixels. Our own images go the same way.
"""

import contextlib
import hashlib
import json
import os
import tempfile
import time

from matrilysin.audio import confined, ffmpeg, run
from matrilysin.net import DownloadError, download

MAX_ART_BYTES = 20 * 1024 * 1024
ART_DEADLINE_S = 60
REFRESH_S = 24 * 3600  # upstream may change its art without changing the URL

# ffmpeg's demuxers for a lone image. It's told an image's format by its
# content, as the files render gives it have no extension.
IMAGE_FORMATS = ("jpeg_pipe", "png_pipe")
MAX_PIXELS = 6000 * 6000  # decoded, 4 bytes each: ffmpeg's hard limit
# What an image may have, a margin under MAX_PIXELS: ffprobe passes some
# images a little short of it that ffmpeg's decoder then refuses.
MAX_ART_PIXELS = 5000 * 5000
RENDER_TIMEOUT_S = 60  # a 3000 x 3000 cover takes well under a second

# Apple Podcasts takes covers from 1400 x 1400 to 3000 x 3000: art is scaled
# till its longer side is in that range, and refused if its shorter side would
# then be too thin to put an overlay on.
MIN_SIDE = 1400
MAX_SIDE = 3000
MIN_SHORTER_SIDE = 64
OVERLAY_SCALE = 0.4  # of the cover's shorter side: legible in a list of podcasts
OVERLAY_MARGIN = 0.02  # likewise
# On a backdrop, the overlay is this much of the disc's width, and the disc is
# BACKDROP_ALPHA opaque, out of 255: enough to hint at the cover beneath.
ON_BACKDROP = 0.86
BACKDROP_ALPHA = 235

# In every cover's name: raise it when render draws the same images differently,
# so covers are drawn again.
DRAWING = 1


def file_name(art: bytes | None, overlay: bytes | None, backdrop: bool = False) -> str:
    """A name for the cover render makes of these: a new one for a new cover, so
    an app that keeps covers by URL fetches it."""
    images = (hashlib.sha256(image).hexdigest() if image else "" for image in (art, overlay))
    parts = [str(DRAWING), *images, "backdrop" if backdrop else ""]
    return f"cover-{hashlib.sha256(' '.join(parts).encode()).hexdigest()[:16]}.jpg"


def render(art: bytes | None, overlay: bytes | None, backdrop: bool = False) -> bytes:
    """A JPEG of art with overlay in its bottom right corner, on a backdrop if
    asked, and on white where they're transparent. Without art, overlay fills
    it, with no backdrop. Raises RuntimeError if either isn't a PNG or JPEG, or
    is too large."""
    with tempfile.TemporaryDirectory() as tmp:
        images: list[tuple[str, tuple[int, int]]] = []
        for name, image in (("art", art), ("overlay", overlay)):
            if image is not None:
                path = os.path.join(tmp, name)
                with open(path, "wb") as f:
                    f.write(image)
                images.append((path, image_size(path)))
        if not images:
            raise ValueError("no art and no overlay to draw")
        if art is None:
            side = min(max(MIN_SIDE, *images[0][1]), MAX_SIDE)
            width, height = side, side
        else:
            width, height = cover_size(*images[0][1])
        shorter = min(width, height)
        box, margin = round(shorter * OVERLAY_SCALE), round(shorter * OVERLAY_MARGIN)
        # Input 0 is the white; each image is scaled, then laid on what's below.
        filters = [
            f"[1]scale={width}:{height}:force_original_aspect_ratio=decrease[a]",
            "[0][a]overlay=(W-w)/2:(H-h)/2:format=rgb[cover]",
        ]
        if len(images) > 1 and backdrop:
            inner, r = round(box * ON_BACKDROP), box / 2
            edge = f"clip({r}-hypot(X-{r - 0.5}\\,Y-{r - 0.5})+0.5\\,0\\,1)"  # anti-aliased
            filters += [
                f"color=white:s={box}x{box}:d=1,format=rgba,geq=r=255:g=255:b=255:a={BACKDROP_ALPHA}*{edge}[disc]",
                f"[cover][disc]overlay=W-w-{margin}:H-h-{margin}:format=rgb[cover]",
                f"[2]scale={inner}:{inner}:force_original_aspect_ratio=decrease[b]",
                f"[cover][b]overlay=W-{margin}-({box}+w)/2:H-{margin}-({box}+h)/2:format=rgb[cover]",
            ]
        elif len(images) > 1:
            filters += [
                f"[2]scale={box}:{box}:force_original_aspect_ratio=decrease[b]",
                f"[cover][b]overlay=W-w-{margin}:H-h-{margin}:format=rgb[cover]",
            ]
        inputs = [arg for path, _ in images for arg in (*confined_image(), "-i", path)]
        return ffmpeg(
            *("-f", "lavfi", "-i", f"color=white:s={width}x{height}", *inputs),
            *("-filter_complex", ";".join(filters), "-map", "[cover]", "-frames:v", "1"),
            *("-pix_fmt", "yuvj420p", "-q:v", "3", "-f", "mjpeg", "pipe:"),
            context="drawing the cover",
            timeout=RENDER_TIMEOUT_S,
        )


def cover_size(width: int, height: int) -> tuple[int, int]:
    """The size of the cover drawn on art of this size: scaled, keeping its
    shape, till its longer side is from MIN_SIDE to MAX_SIDE. Raises
    RuntimeError if its shorter side would be under MIN_SHORTER_SIDE."""
    longer = max(width, height)
    scale = min(max(longer, MIN_SIDE), MAX_SIDE) / longer
    scaled = round(width * scale), round(height * scale)
    if min(scaled) < MIN_SHORTER_SIDE:
        raise RuntimeError(f"cover: art of {width} x {height} is too thin to draw on")
    return scaled


def confined_image() -> list[str]:
    """audio.confined, for an image: and it's never decoded past MAX_PIXELS,
    however many a few bytes of PNG say it has."""
    return [*confined(IMAGE_FORMATS), "-max_pixels", str(MAX_PIXELS)]


def image_size(path: str) -> tuple[int, int]:
    """path's width and height, or RuntimeError if it isn't one of IMAGE_FORMATS
    or is past MAX_ART_PIXELS. ffprobe gives one past MAX_PIXELS no size, and
    exits 0."""
    flags = ["-v", "error", *confined_image(), "-show_entries", "stream=width,height", "-of", "json"]
    out = json.loads(run("ffprobe", flags, [path], f"probing the cover's {os.path.basename(path)}", RENDER_TIMEOUT_S))
    for stream in out.get("streams", []):
        width, height = int(stream.get("width", 0)), int(stream.get("height", 0))
        if 0 < width * height <= MAX_ART_PIXELS:
            return width, height
    raise RuntimeError(f"cover: {os.path.basename(path)} is not a PNG or JPEG of at most {MAX_ART_PIXELS} pixels")


def upstream_art(url: str, directory: str) -> bytes:
    """The art at url, kept in directory (and nothing else there) and downloaded
    again once it's REFRESH_S old. If that fails, what's kept will do; with
    nothing kept for url, raises DownloadError.

    A failed download waits REFRESH_S too, as a dead host takes ART_DEADLINE_S
    or more a try: what's kept counts as fresh again, or, with nothing kept, a
    note of the error is, and raises it again until then."""
    name = hashlib.sha256(url.encode()).hexdigest()[:16]
    path = os.path.join(directory, name)
    failed = path + ".failed"
    if fresh(failed) and not os.path.exists(path):
        with open(failed, encoding="utf-8") as f:
            raise DownloadError(f.read())
    if not fresh(path):
        try:
            download(url, path, max_bytes=MAX_ART_BYTES, deadline_s=ART_DEADLINE_S)
        except DownloadError as err:
            if not os.path.exists(path):
                with open(failed, "w", encoding="utf-8") as f:
                    f.write(str(err))
                raise
            os.utime(path)
    for other in os.listdir(directory):
        if other != name:
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(directory, other))
    with open(path, "rb") as f:
        return f.read()


def fresh(path: str) -> bool:
    """Whether path exists and changed in the last REFRESH_S."""
    try:
        return time.time() - os.path.getmtime(path) <= REFRESH_S
    except FileNotFoundError:
        return False
