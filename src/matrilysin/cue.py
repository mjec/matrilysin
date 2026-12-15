"""Cut a cue clip from a few times you heard the cue, and check it.

    uv run matrilysin cue ep1.mp3@12:34 ep1.mp3@45:10 ep2.mp3@3:02 --length 6

Each OCCURRENCE is FILE@TIME: about when the cue starts, as SS, MM:SS or
HH:MM:SS, give or take --slop seconds. --length is about how long it runs. Give
two or more, from more than one episode if you can: a clip cut from one episode
may fit only that episode's mastering.

It lines the occurrences up and keeps the longest stretch where they all agree,
cut from whichever occurrence agrees best with the rest. The edges the host
talks over differ between occurrences, so they are left out of the clip, and so
out of the cut: a cut that starts late or ends early leaves a sliver of bumper
in, never show. The clip is written as 8 kHz mono WAV, the samples the matcher
sees.

Then it matches the clip against every episode given and reports its score at
each time given, and at each quarter of the clip there (what rescues a
talked-over cue), and every match at a time not given. Check those by ear: each
is a cue you didn't list, or show audio the clip would cut. Exits 1 if the clip
misses a time given. Needs ffmpeg on PATH.
"""

import argparse
import dataclasses
import os
import re
import shutil
import sys
import wave
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from matrilysin import audio, match
from matrilysin.match import RATE, Audio

# Occurrences are compared over stretches FRAME_S long, STEP_S apart. The clip
# stops up to FRAME_S + STEP_S short of each edge of what they share, never past.
FRAME_S = 0.1
STEP_S = 0.02
MIN_ALIGN = 0.5  # a probe from the cue scores more than this where the cue is
NEAR_S = 1.0  # a match this close to where an occurrence was found is that one
DEFAULT_SLOP = 2.0
DEFAULT_MIN_LENGTH = 1.0


class CueError(Exception):
    """The occurrences don't give a clip; the message says which, and why."""


@dataclasses.dataclass(frozen=True)
class Window:
    """The audio around one occurrence."""

    label: str  # FILE@TIME, as given
    samples: Audio
    start: float  # seconds into the episode of samples[0]
    at: int  # the sample the cue was said to start at


@dataclasses.dataclass(frozen=True)
class Clip:
    samples: Audio
    source: int  # the window it is cut from
    at: list[float]  # seconds into the episode it starts at, one per window
    score: float  # its worst best score in the other windows
    notes: list[str]


@dataclasses.dataclass(frozen=True)
class Found:
    """The clip's scores at a time given: the whole clip, and its quarters."""

    label: str
    score: float
    first_quarter: float
    last_quarter: float


@dataclasses.dataclass(frozen=True)
class Report:
    found: list[Found]
    unstated: list[tuple[str, match.Match]]  # (file, match) at no time given
    best_miss: float  # the best peak below thresh in any episode


def parse_occurrence(text: str) -> tuple[str, float]:
    """FILE@TIME as (FILE, seconds). TIME is after the last @."""
    path, sep, time = text.rpartition("@")
    if not sep or not path or not re.fullmatch(r"(\d+:){0,2}\d+(\.\d+)?", time):
        raise ValueError(f"{text!r} is not FILE@TIME, with TIME as SS, MM:SS or HH:MM:SS")
    seconds = 0.0
    for p in time.split(":"):
        seconds = seconds * 60 + float(p)
    return path, seconds


def ncc_frames(a: Audio, b: Audio, frame: int) -> npt.NDArray[np.float64]:
    """The normalised cross-correlation of a and b, the same length, over each
    frame-sample stretch: one score per start. Near silence scores 0, so it never
    counts as agreeing."""
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)

    def sums(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        c = np.concatenate(([0.0], np.cumsum(x)))
        return c[frame:] - c[:-frame]

    dot, ea, eb = sums(a64 * b64), sums(a64 * a64), sums(b64 * b64)
    floor = 1e-4 * max(float(ea.mean()), float(eb.mean()))
    ok = (ea > floor) & (eb > floor)
    out = np.zeros(dot.size)
    out[ok] = dot[ok] / np.sqrt(ea[ok] * eb[ok])
    return out


def longest_run(ok: npt.NDArray[np.bool_]) -> tuple[int, int]:
    """[first, end) of the longest run of True in ok; (0, 0) if there is none."""
    edges = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if starts.size == 0:
        return 0, 0
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def best_score(hay: Audio, needle: Audio) -> tuple[int, float]:
    """Where needle scores best in hay, and that score; (0, 0.0) if it can't fit."""
    score = match.similarity(hay, needle)
    if score.size == 0:
        return 0, 0.0
    k = int(np.argmax(score))
    return k, float(score[k])


@dataclasses.dataclass(frozen=True)
class _Try:
    """One window's attempt as the source of the clip."""

    clip: Clip | None
    problem: str  # why there is no clip
    badness: float  # how far it got: the lower the better its problem explains failure


def align(windows: Sequence[Window], ref: int, length_s: float, rate: int) -> tuple[list[int], float, int]:
    """Line windows up with windows[ref]: sample j of ref is sample j +
    offsets[i] of window i. Returns (offsets, the worst window's score, that
    window).

    A probe half length_s long finds ref's cue in each other window. The host
    may talk over either end of the cue, so there are three: from the start of
    where ref's cue should be, its middle, and its end. The one whose worst
    window scores best wins.
    """
    ref_w = windows[ref].samples
    probe_len = min(round(length_s / 2 * rate), ref_w.size)
    best: tuple[list[int], float, int] = ([0] * len(windows), -1.0, ref)
    for quarter in (0, 1, 2):
        probe_at = min(max(0, windows[ref].at + round(quarter * length_s / 4 * rate)), ref_w.size - probe_len)
        probe = ref_w[probe_at : probe_at + probe_len]
        offsets, worst, worst_i = [0] * len(windows), 1.0, ref
        for i, w in enumerate(windows):
            if i != ref:
                k, score = best_score(w.samples, probe)
                offsets[i] = k - probe_at
                if score < worst:
                    worst, worst_i = score, i
        if worst > best[1]:
            best = (offsets, worst, worst_i)
    return best


def _try_source(  # noqa: PLR0913, PLR0917 -- one step of find_clip, with its arguments
    windows: Sequence[Window], ref: int, length_s: float, rate: int, thresh: float, min_length_s: float
) -> _Try:
    ref_w = windows[ref].samples
    offsets, worst_score, worst_i = align(windows, ref, length_s, rate)
    if worst_score < MIN_ALIGN:
        return _Try(
            None,
            f"the cue at {windows[ref].label} is not at {windows[worst_i].label} "
            f"(best score {worst_score:.2f}): check that time",
            2 - worst_score,
        )

    lo = max(0, *(-d for d in offsets))
    hi = min(w.samples.size - d for w, d in zip(windows, offsets, strict=True))
    frame, step = round(FRAME_S * rate), round(STEP_S * rate)
    if hi - lo < frame:
        return _Try(None, f"the occurrences overlap {(hi - lo) / rate:.2f} s, less than {FRAME_S} s", 1)
    worst = np.full(hi - lo - frame + 1, np.inf)
    for i, (w, d) in enumerate(zip(windows, offsets, strict=True)):
        if i != ref:
            worst = np.minimum(worst, ncc_frames(ref_w[lo:hi], w.samples[lo + d : hi + d], frame))
    first, end = longest_run(worst[::step] >= thresh)
    # A frame agrees if it holds some cue, however little: a loud cue swamps the
    # rest. So the cue's edge may be anywhere in the run's outermost frames, but
    # runs through their inner ends: the clip stops there, never past the cue.
    start, stop = lo + first * step + frame, lo + (end - 1) * step
    agree_s = max(0, stop - start) / rate
    if agree_s < min_length_s:
        return _Try(
            None,
            f"the occurrences line up, but agree for {agree_s:.2f} s at most, under --min-length "
            f"{min_length_s} s; the best they agree anywhere is {float(worst.max()):.2f}, against --thresh {thresh}",
            1 - agree_s / min_length_s,
        )

    notes: list[str] = []
    if first == 0 or stop + frame >= hi - step:
        notes.append("the clip runs to the edge of an occurrence's window: the cue may be longer; try more --length")
    clip = ref_w[start:stop]
    score = min(best_score(w.samples, clip)[1] for i, w in enumerate(windows) if i != ref)
    at = [w.start + (start + d) / rate for w, d in zip(windows, offsets, strict=True)]
    return _Try(Clip(clip, ref, at, score, notes), "", 0)


def find_clip(
    windows: Sequence[Window],
    length_s: float,
    rate: int = RATE,
    thresh: float = match.DEFAULT_THRESH,
    min_length_s: float = DEFAULT_MIN_LENGTH,
) -> Clip:
    """The longest stretch all the windows share, cut from whichever window's
    cut scores best in all the others.

    Each window in turn is the source: a probe from the middle of where its cue
    should be (length_s from its at) finds the cue in every other window, which
    lines them up. Then the stretch is the longest run of FRAME_S frames where
    every window scores thresh or more against the source, less its outermost
    frame at each end: the cue's edge is somewhere in that frame.

    Raises CueError if no window gives a clip at least min_length_s long.
    """
    if len(windows) < 2:  # noqa: PLR2004 -- one occurrence agrees with itself everywhere
        raise CueError("need two or more occurrences to compare")
    tries = [_try_source(windows, i, length_s, rate, thresh, min_length_s) for i in range(len(windows))]
    clips = [t.clip for t in tries if t.clip]
    if not clips:
        raise CueError(min(tries, key=lambda t: t.badness).problem)
    return max(clips, key=lambda c: c.score)


def score_at(hay: Audio, needle: Audio, at: int) -> float:
    """needle's similarity to hay at sample at, or 0.0 if it runs off the end."""
    if at < 0 or at + needle.size > hay.size:
        return 0.0
    return float(match.similarity(hay[at : at + needle.size], needle)[0])


def check(
    episodes: Mapping[str, Audio],
    clip: Audio,
    given: Sequence[tuple[str, str, float]],
    rate: int = RATE,
    thresh: float = match.DEFAULT_THRESH,
) -> Report:
    """Match clip against episodes ({file: samples}). given is (label, file,
    seconds the clip starts at): each one's scores, then every match nowhere
    near one."""
    q = clip.size // 4
    found: list[Found] = []
    for label, file, seconds in given:
        hay, k = episodes[file], round(seconds * rate)
        found.append(
            Found(
                label,
                score_at(hay, clip, k),
                score_at(hay, clip[:q], k),
                score_at(hay, clip[clip.size - q :], k + clip.size - q),
            )
        )
    unstated: list[tuple[str, match.Match]] = []
    best_miss = 0.0
    for file, hay in episodes.items():
        matches, miss = match.find_cue(hay, clip, rate, thresh)
        best_miss = max(best_miss, miss)
        expected = [s for _, f, s in given if f == file]
        unstated += [(file, m) for m in matches if all(abs(m.start - s) > NEAR_S for s in expected)]
    return Report(found, unstated, best_miss)


def write_wav(path: str, samples: Audio, rate: int = RATE) -> None:
    """samples as 16-bit mono WAV."""
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(np.asarray(samples).astype("<i2").tobytes())


def fmt_time(seconds: float) -> str:
    """M:SS.ss, or H:MM:SS.ss: precise enough to find in an editor."""
    m, s = divmod(seconds, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02}:{s:05.2f}" if h else f"{m}:{s:05.2f}"


def windows_for(
    episodes: Mapping[str, npt.NDArray[np.integer[Any]]],
    occurrences: Sequence[tuple[str, str, float]],
    length_s: float,
    slop_s: float,
) -> list[Window]:
    """A window per (label, file, seconds): from slop_s before seconds to
    length_s + slop_s after, within the episode."""
    windows: list[Window] = []
    for label, file, seconds in occurrences:
        hay = episodes[file]
        lo = max(0, round((seconds - slop_s) * RATE))
        hi = min(hay.size, round((seconds + length_s + slop_s) * RATE))
        if lo >= hi:
            raise CueError(f"{label} is past the end of {file} ({fmt_time(hay.size / RATE)})")
        windows.append(Window(label, hay[lo:hi], lo / RATE, round(seconds * RATE) - lo))
    return windows


def print_report(report: Report, thresh: float) -> None:
    print(f"at the times given (whole clip, first 1/4, last 1/4; a match scores {thresh} or more):")
    for f in report.found:
        mark = "" if f.score >= thresh else "  MISSED"
        print(f"  {f.label}: {f.score:.2f}, {f.first_quarter:.2f}, {f.last_quarter:.2f}{mark}")
    if report.unstated:
        print("matches at times not given: listen to each, it may be show audio the clip would cut:")
        for file, m in report.unstated:
            print(f"  {os.path.basename(file)}@{fmt_time(m.start)}: {m.score:.2f}")
    else:
        print("no matches at times not given")
    print(f"best score below {thresh} anywhere: {report.best_miss:.2f}")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="matrilysin cue", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("occurrences", nargs="+", metavar="OCCURRENCE", help="FILE@TIME, two or more")
    ap.add_argument("--length", type=float, required=True, help="about how long the cue runs, in seconds")
    ap.add_argument(
        "--slop",
        type=float,
        default=DEFAULT_SLOP,
        help="how far off each TIME may be, in seconds (default: %(default)s)",
    )
    ap.add_argument(
        "--thresh",
        type=float,
        default=match.DEFAULT_THRESH,
        help="score at which occurrences agree, and the clip matches (default: %(default)s)",
    )
    ap.add_argument(
        "--min-length",
        type=float,
        default=DEFAULT_MIN_LENGTH,
        help="the shortest clip worth having, in seconds (default: %(default)s)",
    )
    ap.add_argument("-o", "--output", default="cue.wav", help="the WAV to write (default: %(default)s)")
    args = ap.parse_args(argv)

    occurrences: list[tuple[str, str, float]] = []
    for text in args.occurrences:
        try:
            occurrences.append((text, *parse_occurrence(text)))
        except ValueError as err:
            ap.error(str(err))
    if len(occurrences) < 2:  # noqa: PLR2004 -- one occurrence agrees with itself everywhere
        ap.error("give two or more occurrences")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: decoding needs it.")

    try:
        episodes: dict[str, npt.NDArray[np.int16]] = {}
        for _, file, _ in occurrences:
            if file not in episodes:
                print(f"decoding {file}", flush=True)
                episodes[file] = audio.decode(file)
        windows = windows_for(episodes, occurrences, args.length, args.slop)
        clip = find_clip(windows, args.length, thresh=args.thresh, min_length_s=args.min_length)
    except (RuntimeError, CueError) as err:
        sys.exit(f"matrilysin cue: {err}")

    write_wav(args.output, clip.samples)
    print(
        f"wrote {args.output}: {clip.samples.size / RATE:.2f} s from {windows[clip.source].label}, "
        f"starting {fmt_time(clip.at[clip.source])}; its worst score at another time given is {clip.score:.2f}"
    )
    for note in clip.notes:
        print(f"note: {note}")
    if len(episodes) == 1:
        print("note: every occurrence is from one episode; the clip may fit only its mastering")

    given = [(label, file, at) for (label, file, _), at in zip(occurrences, clip.at, strict=True)]
    report = check(episodes, clip.samples, given, thresh=args.thresh)
    print_report(report, args.thresh)
    print(f"to see it: uv run matrilysin plot {occurrences[0][1]} {args.output} --quarters")
    if any(f.score < args.thresh for f in report.found):
        sys.exit(1)


if __name__ == "__main__":
    main()
