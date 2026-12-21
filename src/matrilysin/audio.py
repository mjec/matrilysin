"""Check, decode and cut audio with ffprobe and ffmpeg, which must be on PATH.

Cuts stream-copy, so the audio kept is never re-encoded. A tool killed by a
signal (the OOM killer, say) raises ChildProcessError, an OSError: this
machine's problem, not the file's.

Each command is logged whole, at DEBUG, to the "matrilysin.audio" logger: an
error says only what was being done, and why it failed.
"""

import json
import logging
import os
import shlex
import subprocess
import tempfile
from collections.abc import Collection, Iterable, Sequence

import numpy as np
import numpy.typing as npt

from matrilysin.match import RATE

# Containers an episode comes in, as ffprobe names them: those of
# feed.AUDIO_EXTENSIONS. ffprobe names MP4's "mov,mp4,m4a,3gp,3g2,mj2". They're
# also the demuxers ffmpeg may read an episode with: -format_whitelist matches
# any of a demuxer's names.
EPISODE_FORMATS = frozenset({"mp3", "mov", "mp4", "m4a", "aac", "ogg"})
# What an error keeps of a tool's stderr, on one line. At -loglevel error the
# first line is the cause, and the rest a summary, or the same error again for
# each frame of a bad file.
STDERR_CHARS = 300
PROBE_TIMEOUT_S = 60  # reading the headers of a local file takes well under a second


logger = logging.getLogger(__name__)


class NotAudioError(Exception):
    """A file that isn't an episode's audio: not one of EPISODE_FORMATS, or no
    audio stream in it, or nothing ffprobe can read."""


class TooLongError(Exception):
    """Audio that runs to decode's max_seconds, and so wasn't decoded whole."""


def run(tool: str, flags: Sequence[str], args: Sequence[str], context: str, timeout: float | None) -> bytes:
    """Run tool with flags and args and return its stdout. An error is context,
    then the start of what tool said: context names the file, so it and the code
    say how the tool was run. The command is too long for fetch's log lines,
    which would cut it short and lose why: it's logged at DEBUG instead. trial.py
    keeps only the error, not the traceback."""
    argv = [tool, *flags, *args]
    logger.debug("%s", shlex.join(argv))
    p = subprocess.run(argv, capture_output=True, check=False, timeout=timeout)
    if p.returncode < 0:
        raise ChildProcessError(f"{context}: {tool} killed by signal {-p.returncode}")
    if p.returncode != 0:
        said = "; ".join(line for line in p.stderr.decode(errors="replace").splitlines() if line.strip())
        raise RuntimeError(f"{context}: {tool} failed: {said[:STDERR_CHARS]}")
    return p.stdout


def confined(formats: Iterable[str]) -> list[str]:
    """Input options that let ffmpeg or ffprobe read only these demuxers, and
    only from local files: for an episode, which upstream chose. Checked with
    ffmpeg 7.1: anything else fails "not on whitelist", and the concat
    demuxer passes both lists on to the files it opens."""
    return ["-protocol_whitelist", "file", "-format_whitelist", ",".join(formats)]


def ffmpeg(*args: str, context: str, timeout: float | None = None) -> bytes:
    """Run ffmpeg with args and return its stdout."""
    return run("ffmpeg", ["-nostdin", "-loglevel", "error", "-y"], args, context, timeout)


def check_audio(path: str) -> None:
    """Raise NotAudioError unless ffprobe finds path is one of EPISODE_FORMATS,
    with an audio stream. ffprobe may only use those demuxers: it's the first
    thing to parse an episode. The format check below still stands, in case
    another ffmpeg treats the whitelist differently."""
    flags = [
        *("-v", "error", *confined(sorted(EPISODE_FORMATS))),
        *("-show_entries", "format=format_name:stream=codec_type", "-of", "json"),
    ]
    try:
        out = json.loads(run("ffprobe", flags, [path], f"probing {path}", PROBE_TIMEOUT_S))
    except RuntimeError as err:
        raise NotAudioError(str(err)) from err
    except subprocess.TimeoutExpired as err:
        raise NotAudioError(f"check_audio: ffprobe took over {PROBE_TIMEOUT_S} s on {path}") from err
    name: str = out.get("format", {}).get("format_name", "")
    if not EPISODE_FORMATS & set(name.split(",")):
        raise NotAudioError(f"check_audio: {path} is {name or 'of no format'}, not an episode's container")
    if not any(s.get("codec_type") == "audio" for s in out.get("streams", [])):
        raise NotAudioError(f"check_audio: {path} has no audio stream")


def decode(
    path: str, max_seconds: float | None = None, timeout: float | None = None, formats: Collection[str] | None = None
) -> npt.NDArray[np.int16]:
    """Mono 8 kHz int16 samples, as raw PCM: no container header to mistake for
    audio. Kept as int16, a quarter of float64's size; similarity() converts a
    chunk at a time.

    Sample k is at k / RATE s on the file's own timeline, with silence for a
    start offset or a gap in its timestamps: write_cut's inpoints and outpoints
    are on that timeline. Decoding from the first sample instead put an M4A or
    Ogg file that starts at 3 s 3 s off, so its cut left the ad in and cut show.

    Raises TooLongError if the audio runs to max_seconds, rather than return
    its start: cuts planned on a truncated decode would cut the rest. With
    formats, ffmpeg may read path only with those demuxers, and only as a
    local file; without, anything goes (a cue clip, which is WAV).
    """
    cap = ["-t", str(max_seconds)] if max_seconds is not None else []
    confine = confined(sorted(formats)) if formats is not None else []
    out = ffmpeg(
        *("-copyts", *confine, "-i", path, *cap, "-vn", "-af", "aresample=async=1:first_pts=0"),
        *("-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:"),
        context=f"decoding {path}",
        timeout=timeout,
    )
    samples = np.frombuffer(out, np.int16)
    if max_seconds is not None and samples.size >= max_seconds * RATE:
        raise TooLongError(f"decode: {path} runs to the {max_seconds} s cap")
    return samples


def write_cut(src: str, dest: str, keep: Iterable[tuple[float, float]], formats: Collection[str] | None = None) -> None:
    """Stream-copy the keep segments into dest (no re-encode). formats
    confines reading src as decode's does."""
    quoted = "'" + os.path.abspath(src).replace("'", "'\\''") + "'"
    lines = ["ffconcat version 1.0"]
    for start, end in keep:
        lines += [f"file {quoted}", f"inpoint {start:.3f}", f"outpoint {end:.3f}"]
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    try:
        confine = confined(["concat", *sorted(formats)]) if formats is not None else []
        ffmpeg(*confine, "-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy", dest, context=f"cutting {src}")
    finally:
        os.remove(f.name)


def write_snippet(src: str, dest: str, start: float, end: float, formats: Collection[str] | None = None) -> None:
    """Stream-copy src from start to end into dest. formats confines reading
    src as decode's does."""
    confine = confined(sorted(formats)) if formats is not None else []
    ffmpeg(
        *confine,
        *("-ss", f"{start:.3f}", "-i", src, "-t", f"{end - start:.3f}", "-c", "copy", dest),
        context=f"cutting a snippet of {src}",
    )
