"""Decode and cut audio with ffmpeg, which must be on PATH.

Cuts stream-copy, so the audio kept is never re-encoded.
"""

import os
import shlex
import subprocess
import tempfile
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from matrilysin.match import RATE


def ffmpeg(*args: str, context: str) -> bytes:
    """Run ffmpeg with args and return its stdout. context leads the error
    message: trial.py keeps only that message, not the traceback."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], capture_output=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"{context}: ffmpeg {shlex.join(args)} failed: {p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def decode(path: str) -> npt.NDArray[np.int16]:
    """Mono 8 kHz int16 samples, as raw PCM: no container header to mistake for
    audio. Kept as int16, a quarter of float64's size; similarity() converts a
    chunk at a time."""
    return np.frombuffer(
        ffmpeg("-i", path, "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:", context="decode"), np.int16
    )


def write_cut(src: str, dest: str, keep: Iterable[tuple[float, float]]) -> None:
    """Stream-copy the keep segments into dest (no re-encode)."""
    quoted = "'" + os.path.abspath(src).replace("'", "'\\''") + "'"
    lines = ["ffconcat version 1.0"]
    for start, end in keep:
        lines += [f"file {quoted}", f"inpoint {start:.3f}", f"outpoint {end:.3f}"]
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    try:
        ffmpeg("-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy", dest, context=f"cutting {src}")
    finally:
        os.remove(f.name)


def write_snippet(src: str, dest: str, start: float, end: float) -> None:
    ffmpeg("-ss", f"{start:.3f}", "-i", src, "-t", f"{end - start:.3f}", "-c", "copy", dest, context="write_snippet")
