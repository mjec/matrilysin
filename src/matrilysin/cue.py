"""Cut a cue clip from a few times you heard the cue, and check it.

    uv run matrilysin cue --feed URL --dir eps --exclude "best of"  # 1. download 5
    uv run matrilysin cue eps/A.mp3@12:34 eps/B.mp3@3:02 --length 6 --dir eps
                                                                    # 2. cut, check

--feed downloads --sample episodes, picked at random from the feed's last year,
into --dir, and stops if no times are given: listen to them for the cue. The
pick is saved in --dir, so a later run reuses it.

Each OCCURRENCE is FILE@TIME: about when the cue starts, as SS, MM:SS or
HH:MM:SS, give or take --slop seconds. --length is about how long it runs. Give
two or more, from more than one episode if you can: a clip cut from one episode
may fit only that episode's mastering.

It lines the occurrences up, whichever way up each one's waveform is, and keeps
the longest stretch where they all agree, cut from whichever occurrence agrees
best with the rest. Quiet cue between loud parts need only agree loosely, but
silence never counts, and the stretch starts and ends where they agree closely.
The edges the host talks over differ between occurrences, so they are left out
of the clip, and so out of the cut: a cut that starts late or ends early leaves
a sliver of bumper in, never show. The clip is written as 8 kHz mono WAV, the
samples the matcher sees.

Then it matches the clip against every episode given, and every one in --dir,
timed or not. It reports its score at each time given, and at each quarter of
the clip there (what rescues a talked-over cue), then each episode's matches,
starring those at no time given. Check those by ear: each is a cue you didn't
list, or show audio the clip would cut. An episode with fewer or more matches
than the rest is worth a listen too: on real audio, a clip that locked onto the
wrong recurring sound showed up that way, not in its scores at the times given.
Exits 1 if the clip misses a time given. Needs ffmpeg on PATH.
"""

import argparse
import dataclasses
import datetime
import json
import os
import random
import re
import shutil
import sys
import wave
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from matrilysin import audio, match
from matrilysin.feed import AUDIO_EXTENSIONS, Episode, episode_filename, parse_feed
from matrilysin.match import RATE, Audio
from matrilysin.net import DownloadError, download, fetch_feed

# Occurrences are compared over stretches FRAME_S long, STEP_S apart. The clip
# stops up to FRAME_S + STEP_S short of each edge of what they share, never past.
FRAME_S = 0.1
STEP_S = 0.02
MIN_ALIGN = 0.5  # a probe from the cue scores more than this where the cue is
# Between frames that agree, frames that score this or more in every occurrence
# are the same audio, quieter: a bed under room tone that differs. Show audio
# that differs, and silence, score about 0.
BRIDGE = 0.4
NEAR_S = 1.0  # a match this close to where an occurrence was found is that one
DEFAULT_SLOP = 2.0
DEFAULT_MIN_LENGTH = 1.0
DEFAULT_SAMPLE = 5
SAMPLE_WINDOW_DAYS = 365  # --feed picks from the year before the newest episode
SELECTION = "selection.json"  # --feed's pick, in --dir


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
    # file -> its matches, each with whether it is at a time given
    by_file: dict[str, list[tuple[match.Match, bool]]]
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


def longest_span(strong: npt.NDArray[np.bool_], weak: npt.NDArray[np.bool_]) -> tuple[int, int]:
    """[first, end) of the longest stretch that starts and ends True in strong
    and is True in weak throughout; (0, 0) if there is none. strong implies
    weak."""
    edges = np.diff(np.concatenate(([0], weak.astype(np.int8), [0])))
    best = (0, 0)
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        hits = np.flatnonzero(strong[a:b])
        if hits.size and hits[-1] + 1 - hits[0] > best[1] - best[0]:
            best = (int(a + hits[0]), int(a + hits[-1] + 1))
    return best


def best_correlation(hay: Audio, needle: Audio) -> tuple[int, float]:
    """Where needle scores best in hay, in either polarity (an inverted one only
    if clearly better, as for find_cue), and its correlation there: negative if
    it is inverted. (0, 0.0) if it can't fit."""
    score = match.correlation(hay, needle)
    if score.size == 0:
        return 0, 0.0
    k = int(np.argmax(match.polarity_ranked(score)))
    return k, float(score[k])


def best_score(hay: Audio, needle: Audio) -> tuple[int, float]:
    """Where needle scores best in hay, and that score; (0, 0.0) if it can't fit."""
    k, score = best_correlation(hay, needle)
    return k, abs(score)


@dataclasses.dataclass(frozen=True)
class _Try:
    """One window's attempt as the source of the clip."""

    clip: Clip | None
    problem: str  # why there is no clip
    badness: float  # how far it got: the lower the better its problem explains failure


def align(windows: Sequence[Window], ref: int, length_s: float, rate: int) -> tuple[list[int], list[int], float, int]:
    """Line windows up with windows[ref]: sample j of ref is sample j +
    offsets[i] of window i, times polarities[i], which is -1 if window i is
    inverted against ref and 1 if not. Returns (offsets, polarities, the worst
    window's score, that window).

    A probe half length_s long finds ref's cue in each other window. The host
    may talk over either end of the cue, so there are three: from the start of
    where ref's cue should be, its middle, and its end. The one whose worst
    window scores best wins.
    """
    ref_w = windows[ref].samples
    probe_len = min(round(length_s / 2 * rate), ref_w.size)
    best: tuple[list[int], list[int], float, int] = ([0] * len(windows), [1] * len(windows), -1.0, ref)
    for quarter in (0, 1, 2):
        probe_at = min(max(0, windows[ref].at + round(quarter * length_s / 4 * rate)), ref_w.size - probe_len)
        probe = ref_w[probe_at : probe_at + probe_len]
        offsets, polarities, worst, worst_i = [0] * len(windows), [1] * len(windows), 1.0, ref
        for i, w in enumerate(windows):
            if i != ref:
                k, score = best_correlation(w.samples, probe)
                offsets[i] = k - probe_at
                polarities[i] = -1 if score < 0 else 1
                if abs(score) < worst:
                    worst, worst_i = abs(score), i
        if worst > best[2]:
            best = (offsets, polarities, worst, worst_i)
    return best


def _try_source(  # noqa: PLR0913, PLR0917 -- one step of find_clip, with its arguments
    windows: Sequence[Window], ref: int, length_s: float, rate: int, thresh: float, min_length_s: float
) -> _Try:
    ref_w = windows[ref].samples
    offsets, polarities, worst_score, worst_i = align(windows, ref, length_s, rate)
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
    for i, (w, d, polarity) in enumerate(zip(windows, offsets, polarities, strict=True)):
        if i != ref:
            # The whole window's polarity, not each frame's own: a frame of audio
            # that differs would get two chances to look alike.
            worst = np.minimum(worst, polarity * ncc_frames(ref_w[lo:hi], w.samples[lo + d : hi + d], frame))
    frames = worst[::step]
    first, end = longest_span(frames >= thresh, frames >= min(BRIDGE, thresh))
    # A frame agrees if it holds some cue, however little: a loud cue swamps the
    # rest. So the cue's edge may be anywhere in the span's outermost frames, but
    # runs through their inner ends: the clip stops there, never past the cue.
    # Only frames inside the span may agree less, as quiet cue does.
    start, stop = lo + first * step + frame, lo + (end - 1) * step
    agree_s = max(0, stop - start) / rate
    if agree_s < min_length_s:
        return _Try(
            None,
            f"the occurrences line up, but agree for {agree_s:.2f} s at most, under --min-length "
            f"{min_length_s} s; the best they agree anywhere is {float(worst.max()):.2f}, against --thresh {thresh}",
            1 - agree_s / min_length_s,
        )

    # Which window's start bounds the overlap, and which window's end.
    first_w = max(range(len(windows)), key=lambda i: -offsets[i])
    last_w = min(range(len(windows)), key=lambda i: windows[i].samples.size - offsets[i])
    notes: list[str] = []
    if first == 0:
        notes.append(
            f"what the occurrences share runs back to the start of the window around {windows[first_w].label}: "
            "it may start further before that time than --slop. If the clip isn't the cue you meant, "
            "check that time, or give more --slop"
        )
    if stop + frame >= hi - step:
        notes.append(
            f"the clip runs to the end of the window around {windows[last_w].label}: "
            "the cue may be longer; give more --length"
        )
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
    every window scores BRIDGE or more against the source, from its first frame
    where every window scores thresh or more to its last, less that outermost
    frame at each end: the cue's edge is somewhere in that frame. So a sparse
    cue, mostly quiet between loud hits, runs from hit to hit, across the quiet
    between them but not across silence.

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
    seconds the clip starts at): each one's scores, then every episode's
    matches, marking those at a time given."""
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
    by_file: dict[str, list[tuple[match.Match, bool]]] = {}
    best_miss = 0.0
    for file, hay in episodes.items():
        matches, miss = match.find_cue(hay, clip, rate, thresh)
        best_miss = max(best_miss, miss)
        expected = [s for _, f, s in given if f == file]
        by_file[file] = [(m, any(abs(m.start - s) <= NEAR_S for s in expected)) for m in matches]
    return Report(found, by_file, best_miss)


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


def print_report(report: Report, thresh: float, given_files: Collection[str]) -> None:
    """report, for a reader: given_files are the episodes with a time given."""
    print(f"at the times given (whole clip, first 1/4, last 1/4; a match scores {thresh} or more):")
    for f in report.found:
        mark = "" if f.score >= thresh else "  MISSED"
        print(f"  {f.label}: {f.score:.2f}, {f.first_quarter:.2f}, {f.last_quarter:.2f}{mark}")
    print("matches in each episode; * is at no time given: listen to each, it may be show audio the clip would cut")
    for file, ms in report.by_file.items():
        name = os.path.basename(file) + ("" if file in given_files else " (no time given)")
        times = ", ".join(f"{fmt_time(m.start)}{'' if at_given else '*'} {m.score:.2f}" for m, at_given in ms)
        print(f"  {name}: {len(ms)} match{'' if len(ms) == 1 else 'es'}" + (f": {times}" if times else ""))
    print(f"best score below {thresh} anywhere: {report.best_miss:.2f}")


def pick_random(episodes: Sequence[Episode], n: int, window_days: int, rng: random.Random) -> list[Episode]:
    """n episodes at random from those within window_days of the newest,
    newest first. All of them if there are n or fewer."""
    if not episodes:
        return []
    dates = {e.guid: datetime.datetime.fromisoformat(e.published) for e in episodes}
    cutoff = max(dates.values()) - datetime.timedelta(days=window_days)
    pool = [e for e in episodes if dates[e.guid] >= cutoff]
    picked = rng.sample(pool, min(n, len(pool)))
    return sorted(picked, key=lambda e: dates[e.guid], reverse=True)


def episodes_in(directory: str) -> list[str]:
    """The audio files in directory, by name."""
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    return [os.path.join(directory, n) for n in names if os.path.splitext(n)[1].lower() in AUDIO_EXTENSIONS]


def episode_files(occurrences: Sequence[tuple[str, str, float]], directory: str | None) -> list[str]:
    """Every episode to match against, once each: those the occurrences name,
    then those in directory. As absolute paths, so one file is one episode
    however it was spelled."""
    files = [f for _, f, _ in occurrences] + (episodes_in(directory) if directory else [])
    return list(dict.fromkeys(os.path.abspath(f) for f in files))


def sample(feed: str, n: int, directory: str, exclude: str | None = None, seed: int | None = None) -> list[str]:
    """Download n episodes of feed, picked at random from its last year, into
    directory, and return their paths. Titles matching exclude (a regex,
    ignoring case) aren't picked.

    The pick is saved as selection.json there, and a later call downloads
    whatever of it is missing rather than pick again: delete it to re-pick.
    """
    os.makedirs(directory, exist_ok=True)
    selection = os.path.join(directory, SELECTION)
    if os.path.exists(selection):
        with open(selection, encoding="utf-8") as f:
            picked = [Episode(**e) for e in json.load(f)]
        print(f"using the {len(picked)} episodes picked in {selection}; delete it to pick again")
    else:
        print(f"fetching {feed}", flush=True)
        eps = parse_feed(fetch_feed(feed))
        if exclude:
            rx = re.compile(exclude, re.IGNORECASE)
            eps = [e for e in eps if not rx.search(e.title)]
        picked = pick_random(eps, n, SAMPLE_WINDOW_DAYS, random.Random(seed))
        with open(selection, "w", encoding="utf-8") as f:
            json.dump([dataclasses.asdict(e) for e in picked], f, indent=2)
    paths: list[str] = []
    for e in picked:
        dest = os.path.join(directory, episode_filename(e))
        if not os.path.exists(dest):
            print(f"downloading {e.published[:10]} {e.title}", flush=True)
            download(e.url, dest)
        paths.append(dest)
    return paths


def parse_args(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[tuple[str, str, float]]]:
    """The arguments, and the OCCURRENCEs as (FILE@TIME, absolute path, seconds)."""
    ap = argparse.ArgumentParser(
        prog="matrilysin cue", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("occurrences", nargs="*", metavar="OCCURRENCE", help="FILE@TIME, two or more")
    ap.add_argument("--length", type=float, help="about how long the cue runs, in seconds; needed with OCCURRENCEs")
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
    ap.add_argument(
        "--dir",
        help="a directory of episodes: the clip is checked against every one, timed or not; --feed downloads to it",
    )
    ap.add_argument("--feed", help="a podcast feed to download a sample of episodes from, into --dir")
    ap.add_argument(
        "--sample", type=int, default=DEFAULT_SAMPLE, help="how many episodes --feed downloads (default: %(default)s)"
    )
    ap.add_argument("--exclude", metavar="REGEX", help="don't download episodes whose title matches (ignoring case)")
    ap.add_argument("--seed", type=int, help="pick the same episodes for the same seed")
    args = ap.parse_args(argv)

    occurrences: list[tuple[str, str, float]] = []
    for text in args.occurrences:
        try:
            path, seconds = parse_occurrence(text)
        except ValueError as err:
            ap.error(str(err))
        occurrences.append((text, os.path.abspath(path), seconds))
    if args.feed and not args.dir:
        ap.error("--feed needs --dir, to download to")
    if not occurrences and not args.feed:
        ap.error("give two or more OCCURRENCEs, or --feed and --dir to download episodes to find them in")
    if len(occurrences) == 1:
        ap.error("give two or more OCCURRENCEs: one agrees with itself everywhere")
    if occurrences and args.length is None:
        ap.error("--length is needed with OCCURRENCEs")
    return args, occurrences


def cut_and_check(args: argparse.Namespace, occurrences: Sequence[tuple[str, str, float]]) -> bool:
    """Find the clip, write it, and report on it. False if it misses a time given."""
    try:
        episodes: dict[str, npt.NDArray[np.int16]] = {}
        for file in episode_files(occurrences, args.dir):
            print(f"decoding {file}", flush=True)
            # Confined as fetch's are: --feed's downloads are anyone's files.
            episodes[file] = audio.decode(file, formats=audio.EPISODE_FORMATS)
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
    given_files = {f for _, f, _ in occurrences}
    if len(given_files) == 1:
        print("note: every occurrence is from one episode; the clip may fit only its mastering")

    given = [(label, file, at) for (label, file, _), at in zip(occurrences, clip.at, strict=True)]
    report = check(episodes, clip.samples, given, thresh=args.thresh)
    print_report(report, args.thresh, given_files)
    print(f"to see it: uv run matrilysin plot {occurrences[0][1]} {args.output} --quarters")
    return all(f.score >= args.thresh for f in report.found)


def main(argv: Sequence[str] | None = None) -> None:
    args, occurrences = parse_args(argv)
    if args.feed:
        try:
            downloaded = sample(args.feed, args.sample, args.dir, exclude=args.exclude, seed=args.seed)
        except (OSError, ValueError, DownloadError) as err:
            sys.exit(f"matrilysin cue: {err}")
        if not occurrences:
            print(f"{len(downloaded)} episodes in {args.dir}:")
            for path in downloaded:
                print(f"  {path}")
            print("Listen for the cue in two or more, from different episodes if you can, and note when it")
            print("starts and about how long it runs. Then, with those times:")
            print(f"  uv run matrilysin cue EPISODE@M:SS EPISODE@M:SS --length SECONDS --dir {args.dir}")
            return
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: decoding needs it.")
    if not cut_and_check(args, occurrences):
        sys.exit(1)


if __name__ == "__main__":
    main()
