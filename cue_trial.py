#!/usr/bin/env python3
"""Trial cue-bounded ad removal across a sample of episodes per show.

A do-nothing script: it walks you through each step and automates the dull ones.
For each show in shows.toml it:

  1. picks a sample of episodes spread over the last year and records the pick,
     so a re-run tests the same episodes;
  2. downloads them;
  3. checks the cue clips exist, and if not, points you at the downloaded
     episodes to clip them from;
  4. finds each cue in each episode, plans the cuts, and writes the cut file and
     each cut-out snippet;
  5. lists each snippet and each join in the cut file to listen to (paths
     relative to the work directory), and asks for a verdict.

A show's exclude regex drops episodes whose title it matches (anywhere in the
title, ignoring case): from the pick, and from an earlier selection.

Every step's result is saved under the work directory, so Ctrl-C is safe and a
re-run carries on where it stopped. At the end it writes summary.md.

    uv run cue_trial.py --workdir ~/cue-trial            # everything still to do
    uv run cue_trial.py --workdir ~/cue-trial --show bb  # one show
    uv run cue_trial.py --workdir ~/cue-trial --rerun    # match again (new clip,
                                                         # thresh or limit); a verdict is
                                                         # kept if the cuts didn't change

Cue kinds, all optional except that begin and end go together unless there is a
bumper:

  head    pre-roll: cut from the start of the file to the end of the first head cue
  begin   mid-roll: cut from a begin cue to the next end cue
  end
  bumper  mid-roll, for shows whose breaks open and close with the same sting:
          each bumper opens a break or closes the open one. A begin (or end) clip
          alongside it is for a break that opens (or closes) differently
  tail    post-roll: cut from the start of a tail cue to the end of the file

Head and tail are decided first, and begin/end matches within clear_zone seconds
of them (after the head, before the tail), or of the file's start and end where
there is no head or tail cut, are ignored: some shows' intro and outro bumpers
hold the same sting as their breaks.

Mid-roll matches a few seconds apart are one bumper. One that matched the bumper
clip can open or close a break. Otherwise it either opens one or closes one: if
it matched both the begin and end clips, the stronger match decides, and a note
says so. Walking through the bumpers in order, one opens a break and the next that
can close it does, if the break comes out no longer than max_break. A break still open at the
end, opened within max_tail seconds of the end of the file, runs to the end. Bumpers less than min_gap
seconds from another are dropped: real ones are separated by ad breaks or show
segments, both longer than that. Anything that does not fit (a begin with no
end, a break longer than max_break, a tail further than max_tail from the end) is
left in and noted: a missed ad beats cut content.

Matching is normalised cross-correlation (cosine similarity, 1.0 = the identical
waveform) on 8 kHz mono, so a quiet cue under a loud show still scores near 1.0
and loud speech does not. A cue scores thresh or more to count on its own.

The host often talks over the show-side edge of a bumper (the start of a begin
cue, the end of an end cue), which drags the whole clip's score down. So the
show-distant quarter of each begin and end clip (both quarters of a bumper
clip) is matched too, and a quarter
scoring rescue_thresh or more completes a break whose other cue is strong. Such a
cut starts (or ends) at the clean quarter, so voiced-over words stay in.
Needs ffmpeg on PATH.
"""
import argparse
import dataclasses
import datetime
import email.utils
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Collection, Iterable, Mapping
from typing import Any, cast

import numpy as np
import numpy.typing as npt
from scipy import signal

RESULT_FORMAT = 7
RATE = 8000
CHUNK_SECONDS = 600  # similarity() works through this much audio at a time
POOL_SAMPLES = RATE // 100  # find_cue looks for peaks among 10 ms block maxima
DEFAULT_THRESH = 0.8
DEFAULT_RESCUE_THRESH = 0.8
DEFAULT_CLEAR_ZONE = 30
DEFAULT_MIN_GAP = 30
MERGE_GAP = 5  # seconds: mid-roll matches closer than this are the same bumper
DEFAULT_EPISODES = 5
DEFAULT_WINDOW_DAYS = 365
USER_AGENT = "cue-trial/0.4"
CUE_KINDS = ("head", "begin", "end", "bumper", "tail")
LIMIT_FOR = {"head": "max_head", "begin": "max_break", "end": "max_break", "bumper": "max_break",
             "tail": "max_tail"}
SHOW_KEYS = {"feed", "exclude", "thresh", "rescue_thresh", "clear_zone", "min_gap", "episodes",
             *CUE_KINDS, *LIMIT_FOR.values()}
VERDICTS = {
    "g": "good",
    "m": "missed an ad",
    "o": "cut content",
    "b": "missed and cut content",
    "x": "unsure",
}

SHOWS_TOML_EXAMPLE = """\
# One table per show. Paths are relative to this file. Each cue is optional, but
# begin and end go together, and each cue needs its limit (seconds, with slack).
# A show whose breaks open and close with the same sting has one clip for both,
# bumper = "cues/show-bumper.wav" (with max_break), and needs begin or end only
# for a break that opens or closes differently. max_tail without a tail clip lets
# a break still open at the end run to the end of the file.
[money-stuff]
feed = "https://example.com/feed.rss"
head = "cues/money-stuff-head.wav"    # pre-roll: start of file to this cue
max_head = 180
begin = "cues/money-stuff-begin.wav"  # mid-roll: begin cue to end cue
end = "cues/money-stuff-end.wav"
max_break = 400
tail = "cues/money-stuff-tail.wav"    # post-roll: this cue to end of file
max_tail = 240
# thresh = 0.8                        # minimum similarity for a cue match
# rescue_thresh = 0.8                 # for the show-distant quarter of a begin/end that completes a break
# clear_zone = 30                     # seconds after the head and before the tail with no begin/end
# min_gap = 30                        # shortest break, and the space every begin/end bumper needs
# episodes = 5                        # how many to sample
# exclude = "best of|trailer"         # skip episodes whose title matches (regex, any case)
"""


# ---------------------------------------------------------------- data

# Decoded audio: int16 from ffmpeg, but tests and cue_plot pass floats too.
Audio = npt.NDArray[np.integer[Any] | np.floating[Any]]
# One normalised cross-correlation score per lag.
Scores = npt.NDArray[np.float32]
# A saved result: see step_run for its keys. It is JSON in and out, so it stays a dict.
Result = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Episode:
    guid: str
    title: str
    published: str  # ISO 8601
    url: str


@dataclasses.dataclass(frozen=True)
class Show:
    name: str
    feed: str
    cues: dict[str, str]  # kind -> absolute path, for the kinds configured
    max_head: int | None
    max_break: int | None
    max_tail: int | None
    thresh: float
    rescue_thresh: float
    clear_zone: float
    min_gap: float
    episodes: int
    exclude: re.Pattern[str] | None = None


@dataclasses.dataclass(frozen=True)
class Match:
    start: float
    end: float
    score: float


@dataclasses.dataclass(frozen=True)
class Cut:
    start: float
    end: float
    kind: str  # head, break, tail

    @property
    def length(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------- pure logic


def load_shows(path: str) -> dict[str, Show]:  # noqa: PLR0912 -- one check after another
    """Read shows.toml into {name: Show}; paths resolve against its directory."""
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    shows: dict[str, Show] = {}
    for name, table in raw.items():
        where = f"{path}: [{name}]"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"{path}: show name {name!r} must be letters, digits, - and _ "
                             "(it becomes a directory name)")
        if not isinstance(table, dict):
            raise ValueError(f"{where} must be a table")
        t = cast(dict[str, Any], table)
        unknown = sorted(set(t) - SHOW_KEYS)
        if unknown:
            raise ValueError(f"{where} has unknown key(s) {', '.join(map(repr, unknown))}; "
                             f"allowed: {', '.join(sorted(SHOW_KEYS))}")
        if "feed" not in t:
            raise ValueError(f"{where} is missing required key 'feed'")
        kinds = [k for k in CUE_KINDS if k in t]
        if not kinds:
            raise ValueError(f"{where} needs at least one cue: {', '.join(CUE_KINDS)}")
        if ("begin" in t) != ("end" in t) and "bumper" not in t:
            raise ValueError(f"{where}: 'begin' and 'end' go together, unless there is a 'bumper'")
        for k in kinds:
            if LIMIT_FOR[k] not in t:
                raise ValueError(f"{where}: {k!r} needs {LIMIT_FOR[k]!r}")
        thresh = float(t.get("thresh", DEFAULT_THRESH))
        rescue_thresh = float(t.get("rescue_thresh", DEFAULT_RESCUE_THRESH))
        for key, value in (("thresh", thresh), ("rescue_thresh", rescue_thresh)):
            if not 0 < value <= 1:
                raise ValueError(f"{where}: {key} {value} must be above 0 and at most 1")
        min_gap = float(t.get("min_gap", DEFAULT_MIN_GAP))
        if min_gap <= 0:
            raise ValueError(f"{where}: min_gap {min_gap} must be above 0")
        exclude_text = t.get("exclude")
        exclude = None
        if exclude_text is not None:
            try:
                exclude = re.compile(exclude_text, re.IGNORECASE)
            except (re.error, TypeError) as err:
                raise ValueError(f"{where}: exclude {exclude_text!r} is not a valid regex: {err}") from None
        shows[name] = Show(
            name=name,
            feed=t["feed"],
            cues={k: os.path.join(base, t[k]) for k in kinds},
            max_head=t.get("max_head"),
            max_break=t.get("max_break"),
            max_tail=t.get("max_tail"),
            thresh=thresh,
            rescue_thresh=rescue_thresh,
            clear_zone=float(t.get("clear_zone", DEFAULT_CLEAR_ZONE)),
            min_gap=min_gap,
            episodes=int(t.get("episodes", DEFAULT_EPISODES)),
            exclude=exclude,
        )
    return shows


def without_excluded(show: Show, eps: Iterable[Episode]) -> list[Episode]:
    """eps less those whose title matches the show's exclude regex."""
    return [e for e in eps if not (show.exclude and show.exclude.search(e.title))]


def similarity(hay: Audio, needle: Audio, chunk: int = CHUNK_SECONDS * RATE) -> Scores:
    """Normalised cross-correlation of needle against every window of hay.

    Returns one float32 score per lag: index k is the cosine similarity of the cue
    starting at sample k (1.0 = the identical waveform). Windows that are near
    silence score 0.

    Works through hay chunk lags at a time, so the float64 working arrays stay the
    size of one chunk however long the episode: a 4.6-hour episode scored in one
    go needed over 5 GB.
    """
    needle64 = np.asarray(needle, dtype=np.float64)
    n = needle64.size
    lags = hay.size - n + 1
    score = np.zeros(max(lags, 0), dtype=np.float32)
    needle_energy = float(np.dot(needle64, needle64))
    # Below this the window is near silence, and its score would be noise over noise.
    silence = needle_energy * 1e-4
    reversed_needle = needle64[::-1]
    for start in range(0, max(lags, 0), chunk):
        stop = min(start + chunk, lags)
        seg = np.asarray(hay[start:stop + n - 1], dtype=np.float64)
        corr = signal.oaconvolve(seg, reversed_needle, mode="valid")
        cum = np.concatenate(([0.0], np.cumsum(seg * seg)))
        window_energy = cum[n:] - cum[:-n]
        ok = window_energy > silence
        part = np.zeros(stop - start)
        part[ok] = corr[ok] / np.sqrt(needle_energy * window_energy[ok])
        score[start:stop] = part
    return score


def find_cue(hay: Audio, needle: Audio, rate: int, thresh: float) -> tuple[list[Match], float]:
    """Where needle occurs in hay, by normalised cross-correlation.

    Returns (matches, best_miss): matches score >= thresh; best_miss is the highest
    peak below thresh, which says how much margin the threshold has. Peaks are at
    least one cue-length apart, so a match's own shoulders don't count as misses.
    """
    n = needle.size
    # Peak-finding on every lag of a long episode needs gigabytes (find_peaks copies
    # to float64, and noise has a local maximum every few samples), so look for
    # peaks among block maxima instead; each keeps its exact lag.
    values, positions = pool_max(similarity(hay, needle), POOL_SAMPLES)
    peaks, _ = signal.find_peaks(values, distance=max(1, n // POOL_SAMPLES))
    matches = [Match(positions[k] / rate, (positions[k] + n) / rate, float(values[k]))
               for k in peaks if values[k] >= thresh]
    misses = values[peaks][values[peaks] < thresh]
    return matches, float(misses.max()) if misses.size else 0.0


def pool_max(score: Scores, size: int) -> tuple[Scores, npt.NDArray[np.intp]]:
    """(values, positions): the maximum of each run of size scores, and its index
    in score. The last run may be short."""
    full = score.size // size * size
    blocks = score[:full].reshape(-1, size)
    best = blocks.argmax(axis=1)
    values = blocks[np.arange(best.size), best]
    positions = best + np.arange(best.size) * size
    if full < score.size:
        j = int(score[full:].argmax())
        values = np.append(values, score[full + j])
        positions = np.append(positions, full + j)
    return values, positions


def far_quarter(kind: str, needle: Audio) -> tuple[Audio, int]:
    """The show-distant quarter of a begin or end clip, and its offset in samples.

    The host talks over the show-side edge of a bumper: the start of a begin cue,
    the end of an end cue. The other edge is the one that stays clean. A bumper
    clip has one of each: far_quarter("begin", ...) and far_quarter("end", ...).
    """
    q = needle.size // 4
    if kind == "begin":
        return needle[needle.size - q:], needle.size - q
    return needle[:q], 0


@dataclasses.dataclass(frozen=True)
class Bumper:
    """Mid-roll matches a few seconds apart: one bumper. begin and end_match are the
    match it opens a break with and the one it closes a break with, or None if it
    does not. One that matched the bumper clip has both."""
    start: float
    end: float
    begin: Match | None
    end_match: Match | None

    @property
    def role(self) -> str:
        if self.begin and self.end_match:
            return "bumper"
        return "begin" if self.begin else "end"


def grouped(matches: Iterable[tuple[Match, str]], merge_gap: float = MERGE_GAP) -> list[list[tuple[Match, str]]]:
    """Group (Match, kind) pairs into lists whose matches are within merge_gap
    seconds of each other, in time order."""
    groups: list[list[tuple[Match, str]]] = []
    for x, kind in sorted(matches, key=lambda p: p[0].start):
        if groups and x.start - max(y.end for y, _ in groups[-1]) <= merge_gap:
            groups[-1].append((x, kind))
        else:
            groups.append([(x, kind)])
    return groups


def bumpers(matches: Mapping[str, list[Match]], notes: list[str], merge_gap: float = MERGE_GAP) -> list[Bumper]:
    """Bumpers from {"begin"/"end"/"bumper": [Match]}, in time order.

    A bumper that matched the bumper clip opens or closes a break, with its
    strongest begin (or end) match if it has one, else its strongest bumper match.
    Otherwise it takes one role: a bumper that matched both the begin and end clips
    is whichever its strongest match was, noted.
    """
    found: list[Bumper] = []
    tagged = [(x, k) for k in ("begin", "end", "bumper") for x in matches.get(k, [])]
    for g in grouped(tagged, merge_gap):
        start, end = g[0][0].start, max(x.end for x, _ in g)
        best_begin, best_end, best_bumper = (
            max((x for x, kind in g if kind == k), key=lambda x: x.score, default=None)
            for k in ("begin", "end", "bumper"))
        if best_bumper:
            found.append(Bumper(start, end, best_begin or best_bumper, best_end or best_bumper))
            continue
        role = "begin" if best_end is None or (best_begin and best_begin.score >= best_end.score) else "end"
        if best_begin and best_end:
            notes.append(f"bumper at {fmt_ts(start)} matched begin {best_begin.score:.2f} and end "
                         f"{best_end.score:.2f}; taken as {role}")
        found.append(Bumper(start, end, best_begin if role == "begin" else None,
                            best_end if role == "end" else None))
    return found


def plan_cuts(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917 -- see the docstring; splitting it hides the order
        matches: Mapping[str, list[Match]], partials: Mapping[str, list[Match]], duration: float,
        max_head: float | None, max_break: float | None, max_tail: float | None, thresh: float,
        rescue_thresh: float, clear_zone: float, min_gap: float) -> tuple[list[Cut], list[str]]:
    """Turn cue matches into cuts.

    matches: {kind: [Match]} of whole clips, for the configured kinds. Only those
    scoring thresh or more count.
    partials: {"begin"/"end": [Match]} of the show-distant quarters (far_quarter;
    a bumper clip's last quarter counts as "begin" and its first as "end").
    One scoring rescue_thresh or more completes a break whose other cue is a
    strong whole-clip match: within max_break of it, at least min_gap long, not
    reaching past the neighbouring bumper, strongest first. A partial alone never
    cuts.

    The head and tail are decided first. Begin and end matches (and quarters) in
    the head cut or within clear_zone seconds after it (or after the file's start,
    if there is no head cut), or within clear_zone seconds before the tail cut or
    in it (or before the file's end), are ignored: some shows' intro and outro
    bumpers hold the same sting as their breaks.

    The rest are grouped into bumpers (see bumpers()). Bumpers less than min_gap seconds from another are dropped. Then,
    in order: outside a break, a bumper that can begin one does; inside, the next
    bumper that can end it does, if the break is no longer than max_break. A begin
    inside a break replaces the open one; a break that would run too long is left
    in, and a bumper clip's bumper starts the next one. That resyncs after a missed
    bumper. A bumper left without a partner may still be rescued: a begin by an end
    quarter after it, an end by a begin quarter before it, and a bumper clip's
    bumper by either, in that order. The last bumper still open, if it can begin a
    break and there is no tail cut, runs to the end of the file when that is no
    more than max_tail seconds (tried after an end quarter, before a begin one).

    A limit of None (no such cue configured) allows nothing: that cut is left in.

    Returns (cuts, notes). Anything ambiguous is left in, with a note saying why.
    """
    cuts: list[Cut] = []
    notes: list[str] = []
    strong = {k: [x for x in ms if x.score >= thresh] for k, ms in matches.items()}
    rescuers = {k: [x for x in ms if x.score >= rescue_thresh] for k, ms in partials.items()}

    heads = strong.get("head", [])
    if heads:
        first, *rest = heads
        if within(first.end, max_head):
            cuts.append(Cut(0.0, first.end, "head"))
        else:
            notes.append(f"head at {fmt_ts(first.start)} ignored: past max_head {max_head} s")
        notes += [f"head at {fmt_ts(h.start)} ignored: only the first head cue counts" for h in rest]

    tail_start: float | None = None
    for t in strong.get("tail", []):
        if tail_start is not None:
            notes.append(f"tail at {fmt_ts(t.start)} ignored: already cutting from an earlier tail")
        elif not within(duration - t.start, max_tail):
            notes.append(f"tail at {fmt_ts(t.start)} ignored: {duration - t.start:.0f} s from the end, "
                         f"longer than max_tail {max_tail} s")
        else:
            cuts.append(Cut(t.start, duration, "tail"))
            tail_start = t.start

    lo_edge = next((c.end for c in cuts if c.kind == "head"), 0.0) + clear_zone
    hi_edge = (tail_start if tail_start is not None else duration) - clear_zone

    def clear(x: Match) -> bool:
        return x.start >= lo_edge and x.end <= hi_edge

    mid = [k for k in ("begin", "end", "bumper") if k in strong]
    what = "/".join(mid)
    zoned = sum(not clear(x) for k in mid for x in strong.get(k, []))
    if zoned:
        notes.append(f"ignored {zoned} {what} match(es) within {clear_zone:g} s of the head, tail or file edge")
    for k in mid:
        if k in strong:
            strong[k] = [x for x in strong[k] if clear(x)]
    for k in ("begin", "end"):
        if k in rescuers:
            rescuers[k] = [x for x in rescuers[k] if clear(x)]

    found = bumpers(strong, notes)
    crowded = {i for i in range(len(found)) for j in (i - 1, i + 1)
               if 0 <= j < len(found)
               and max(found[i].start, found[j].start) - min(found[i].end, found[j].end) < min_gap}
    if crowded:
        notes.append(f"dropped {len(crowded)} {what} event(s) less than {min_gap:g} s from another")
    events = [b for i, b in enumerate(found) if i not in crowded]

    # The bumper that opened the current break: its index into events, and its begin match.
    pending: tuple[int, Match] | None = None
    lonely: list[int] = []  # indexes into events of bumpers that found no partner
    for i, b in enumerate(events):
        if pending is not None and b.end_match:
            opener = events[pending[0]]
            length = b.end_match.end - pending[1].start
            if within(length, max_break):
                cuts.append(Cut(pending[1].start, b.end_match.end, "break"))
                pending = None
                continue
            notes.append(f"{opener.role} at {fmt_ts(opener.start)} to {b.role} at {fmt_ts(b.start)} is "
                         f"{length:.0f} s, longer than max_break {max_break} s; left in")
            pending = (i, b.begin) if b.begin else None
            continue
        if b.begin:
            if pending is not None:
                lonely.append(pending[0])
            pending = (i, b.begin)
        else:
            lonely.append(i)
    if pending is not None:
        lonely.append(pending[0])
    last_open = pending[0] if pending is not None else None

    def rescue_end(i: int, x: Match) -> bool:
        if max_break is None:
            return False
        hi = min(x.start + max_break, events[i + 1].start if i + 1 < len(events) else duration)
        cands = [r for r in rescuers.get("end", [])
                 if r.start >= x.end and r.end <= hi and r.end - x.start >= min_gap]
        if not cands:
            return False
        r = max(cands, key=lambda c: c.score)
        cuts.append(Cut(x.start, r.end, "break"))
        notes.append(f"end rescued at {fmt_ts(r.start)} (first quarter {r.score:.2f}) "
                     f"for {events[i].role} at {fmt_ts(events[i].start)}")
        return True

    def rescue_begin(i: int, x: Match) -> bool:
        if max_break is None:
            return False
        lo = max(x.end - max_break, events[i - 1].end if i > 0 else 0.0)
        cands = [r for r in rescuers.get("begin", [])
                 if r.start >= lo and r.end <= x.start and x.end - r.start >= min_gap]
        if not cands:
            return False
        r = max(cands, key=lambda c: c.score)
        cuts.append(Cut(r.start, x.end, "break"))
        notes.append(f"begin rescued at {fmt_ts(r.start)} (last quarter {r.score:.2f}) "
                     f"for {events[i].role} at {fmt_ts(events[i].start)}")
        return True

    def run_to_end(i: int, x: Match) -> bool:
        if i != last_open or tail_start is not None or not within(duration - x.start, max_tail):
            return False
        cuts.append(Cut(x.start, duration, "tail"))
        notes.append(f"{unpaired(events[i])}; cut to the end of the file, {duration - x.start:.0f} s, "
                     f"within max_tail {max_tail} s")
        return True

    def unpaired(b: Bumper) -> str:
        at = fmt_ts(b.start)
        return {"begin": f"begin at {at} has no end",
                "end": f"end at {at} has no begin",
                "bumper": f"bumper at {at} has no partner"}[b.role]

    for i in sorted(set(lonely)):
        b = events[i]
        if (b.begin and (rescue_end(i, b.begin) or run_to_end(i, b.begin))) or (
                b.end_match and rescue_begin(i, b.end_match)):
            continue
        notes.append(unpaired(b) + ("; ignored" if b.role == "end" else "; left in"))

    return sorted(cuts, key=lambda c: c.start), notes


def within(value: float, limit: float | None) -> bool:
    """Whether value is at most limit. Never with no limit: that cut is not configured."""
    return limit is not None and value <= limit


def keep_segments(cuts: Iterable[Cut], duration: float) -> list[tuple[float, float]]:
    """The parts of the file that survive the cuts."""
    keep: list[tuple[float, float]] = []
    at = 0.0
    for c in cuts:
        if c.start > at:
            keep.append((at, c.start))
        at = max(at, c.end)
    if at < duration:
        keep.append((at, duration))
    return keep


def cut_points_in_output(cuts: Iterable[Cut]) -> list[float]:
    """Where each cut joins in the cut file: its start less everything removed before it."""
    removed = 0.0
    out: list[float] = []
    for c in cuts:
        out.append(c.start - removed)
        removed += c.length
    return out


def parse_feed(xml_bytes: bytes) -> list[Episode]:
    """Episodes with an audio enclosure, newest first."""
    root = ET.fromstring(xml_bytes)
    eps: list[Episode] = []
    for item in root.iter("item"):
        enc = item.find("enclosure")
        url = enc.get("url") if enc is not None else None
        if not url:
            continue
        title = (item.findtext("title") or "").strip()
        guid = (item.findtext("guid") or url).strip()
        pub = item.findtext("pubDate")
        published = email.utils.parsedate_to_datetime(pub) if pub else datetime.datetime.min
        if published.tzinfo is None:
            published = published.replace(tzinfo=datetime.UTC)
        eps.append(Episode(guid=guid, title=title, published=published.isoformat(), url=url))
    if not eps:
        raise ValueError("feed has no items with an enclosure")
    eps.sort(key=lambda e: datetime.datetime.fromisoformat(e.published), reverse=True)
    return eps


def pick_spread(episodes: list[Episode], n: int, window_days: int) -> list[Episode]:
    """n episodes evenly spaced from newest to oldest within window_days of the newest.

    Spreading over time is the point: it tests whether one cue clip still matches
    months later, and catches a show that has re-cut its bumpers.
    """
    newest = datetime.datetime.fromisoformat(episodes[0].published)
    cutoff = newest - datetime.timedelta(days=window_days)
    pool = [e for e in episodes if datetime.datetime.fromisoformat(e.published) >= cutoff]
    if len(pool) <= n:
        return pool
    if n == 1:
        return pool[:1]
    last = len(pool) - 1
    return [pool[round(i * last / (n - 1))] for i in range(n)]


def episode_filename(ep: Episode) -> str:
    date = ep.published[:10]
    slug = re.sub(r"[^a-z0-9]+", "-", ep.title.lower()).strip("-")[:60].rstrip("-")
    ext = os.path.splitext(urllib.parse.urlparse(ep.url).path)[1].lower() or ".mp3"
    return f"{date}-{slug}{ext}"


def fmt_ts(seconds: float) -> str:
    s = round(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


# ---------------------------------------------------------------- audio


def decode(path: str) -> npt.NDArray[np.int16]:
    """Mono 8 kHz int16 samples, as raw PCM: no container header to mistake for
    audio. Kept as int16, a quarter of float64's size; similarity() converts a
    chunk at a time."""
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-vn",
                        "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:"],
                       capture_output=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {p.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(p.stdout, np.int16)


def ffmpeg(*args: str) -> None:
    p = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args],
                       capture_output=True, text=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg {shlex.join(args)} failed: {p.stderr.strip()}")


def write_cut(src: str, dest: str, keep: Iterable[tuple[float, float]]) -> None:
    """Stream-copy the keep segments into dest (no re-encode)."""
    quoted = "'" + os.path.abspath(src).replace("'", "'\\''") + "'"
    lines = ["ffconcat version 1.0"]
    for start, end in keep:
        lines += [f"file {quoted}", f"inpoint {start:.3f}", f"outpoint {end:.3f}"]
    with tempfile.NamedTemporaryFile("w", suffix=".ffconcat", delete=False) as f:
        f.write("\n".join(lines) + "\n")
    try:
        ffmpeg("-f", "concat", "-safe", "0", "-i", f.name, "-c", "copy", dest)
    finally:
        os.remove(f.name)


def write_snippet(src: str, dest: str, start: float, end: float) -> None:
    ffmpeg("-ss", f"{start:.3f}", "-i", src, "-t", f"{end - start:.3f}", "-c", "copy", dest)


# ---------------------------------------------------------------- interaction


def say(text: str = "") -> None:
    print(text, flush=True)


def ask(prompt: str, choices: Collection[str] | None = None) -> str:
    """input() that only accepts one of choices."""
    while True:
        a = input(prompt).strip().lower()
        if choices is None or a in choices:
            return a
        say(f"  please answer one of: {', '.join(repr(c) if c else 'Enter' for c in choices)}")


def read_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def write_json(path: str, data: object) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- steps


class SkipShow(Exception):  # noqa: N818 -- control flow, not an error
    pass


class Paths:
    def __init__(self, workdir: str, show: Show) -> None:
        self.root = os.path.join(workdir, show.name)
        self.selection = os.path.join(self.root, "selection.json")
        self.episodes = os.path.join(self.root, "episodes")
        self.cut = os.path.join(self.root, "cut")
        self.trash = os.path.join(self.root, "trash")
        self.results = os.path.join(self.root, "results")

    def stem(self, ep: Episode) -> str:
        return os.path.splitext(episode_filename(ep))[0]

    def episode(self, ep: Episode) -> str:
        return os.path.join(self.episodes, episode_filename(ep))

    def cut_file(self, ep: Episode) -> str:
        return os.path.join(self.cut, episode_filename(ep))

    def trash_dir(self, ep: Episode) -> str:
        return os.path.join(self.trash, self.stem(ep))

    def result(self, ep: Episode) -> str:
        return os.path.join(self.results, self.stem(ep) + ".json")


def current_result(path: str) -> Result | None:
    """The saved result, or None if there is none or it predates this format."""
    if not os.path.exists(path):
        return None
    r: Result = read_json(path)
    return r if r.get("format") == RESULT_FORMAT else None


def step_cues(workdir: str, show: Show, paths: Paths) -> None:
    while True:
        missing = [p for p in show.cues.values() if not os.path.isfile(p)]
        if not missing:
            return
        say(f"  Cue clip(s) missing: {', '.join(os.path.relpath(p, workdir) for p in missing)}")
        say(f"  Episodes to clip from are in {os.path.relpath(paths.episodes, workdir)}/.")
        say("  To make one: open an episode in Audacity, select just the cue (tight; a")
        say("  second or two of the distinctive part is plenty, and nothing that varies,")
        say("  like the host talking over it), then File > Export Audio, WAV, to that path.")
        say("  Export it unaltered: no normalising or fades.")
        if ask("  [Enter] when done, [s] to skip this show: ", ("", "s")) == "s":
            raise SkipShow


def step_select(show: Show, paths: Paths) -> list[Episode]:
    if os.path.exists(paths.selection):
        saved = [Episode(**e) for e in read_json(paths.selection)]
        kept = without_excluded(show, saved)
        if len(kept) < len(saved):
            say(f"  Excluded {len(saved) - len(kept)} of the {len(saved)} selected episodes by title; "
                "delete selection.json to re-pick a full sample")
        return kept
    say(f"  Fetching {show.feed}")
    req = urllib.request.Request(show.feed, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        feed_eps = parse_feed(r.read())
    eps = without_excluded(show, feed_eps)
    if len(eps) < len(feed_eps):
        say(f"  Excluded {len(feed_eps) - len(eps)} of {len(feed_eps)} episodes by title")
    picked = pick_spread(eps, show.episodes, DEFAULT_WINDOW_DAYS)
    write_json(paths.selection, [dataclasses.asdict(e) for e in picked])
    say(f"  Picked {len(picked)} of {len(eps)} episodes (saved; delete selection.json to re-pick):")
    for e in picked:
        say(f"    {e.published[:10]}  {e.title}")
    return picked


def step_download(paths: Paths, eps: Iterable[Episode]) -> None:
    os.makedirs(paths.episodes, exist_ok=True)
    for e in eps:
        dest = paths.episode(e)
        if os.path.exists(dest):
            continue
        say(f"  Downloading {os.path.basename(dest)}")
        req = urllib.request.Request(e.url, headers={"User-Agent": USER_AGENT})
        tmp = dest + ".part"
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)


def load_needles(show: Show) -> tuple[dict[str, Audio], dict[str, list[Audio]]]:
    """Each cue clip by kind, and the far quarters of the begin and end clips (and the bumper clip) by
    the edge they find."""
    needles: dict[str, Audio] = {k: decode(p) for k, p in show.cues.items()}
    quarters = {k: [far_quarter(k, needles[clip])[0] for clip in (k, "bumper") if clip in needles]
                for k in ("begin", "end")}
    return needles, quarters


def step_run(show: Show, paths: Paths, eps: Iterable[Episode], rerun: bool) -> None:
    os.makedirs(paths.results, exist_ok=True)
    os.makedirs(paths.cut, exist_ok=True)
    loaded = None  # decoded on the first episode that needs them
    for e in eps:
        if current_result(paths.result(e)) and not rerun:
            continue
        if loaded is None:
            loaded = load_needles(show)
        needles, quarters = loaded
        say(f"  Matching: {os.path.basename(paths.episode(e))}")
        previous: Result | None = read_json(paths.result(e)) if os.path.exists(paths.result(e)) else None
        t0 = time.monotonic()
        result: Result = {
            "format": RESULT_FORMAT,
            "episode": dataclasses.asdict(e),
            "settings": {"cues": show.cues, "thresh": show.thresh, "rescue_thresh": show.rescue_thresh,
                         "clear_zone": show.clear_zone, "min_gap": show.min_gap,
                         "max_head": show.max_head, "max_break": show.max_break, "max_tail": show.max_tail},
            "error": None,
            "verdict": None,
            "notes": "",
        }
        trash = paths.trash_dir(e)
        shutil.rmtree(trash, ignore_errors=True)
        if os.path.exists(paths.cut_file(e)):
            os.remove(paths.cut_file(e))
        try:
            hay = decode(paths.episode(e))
            duration = hay.size / RATE
            found = {k: find_cue(hay, n, RATE, show.thresh) for k, n in needles.items()}
            matches = {k: ms for k, (ms, _) in found.items()}
            partials = {k: sorted((x for q in qs for x in find_cue(hay, q, RATE, show.rescue_thresh)[0]),
                                  key=lambda x: x.start)
                        for k, qs in quarters.items() if qs}
            cuts, notes = plan_cuts(matches, partials, duration, show.max_head, show.max_break,
                                    show.max_tail, show.thresh, show.rescue_thresh, show.clear_zone,
                                    show.min_gap)
            result.update(
                duration=duration,
                matches={k: [dataclasses.asdict(x) for x in ms] for k, ms in matches.items()},
                partials={k: [dataclasses.asdict(x) for x in ms] for k, ms in partials.items()},
                best_miss={k: round(miss, 3) for k, (_, miss) in found.items()},
                cuts=[dataclasses.asdict(c) for c in cuts],
                plan_notes=notes,
            )
            if cuts:
                write_cut(paths.episode(e), paths.cut_file(e), keep_segments(cuts, duration))
                os.makedirs(trash)
                ext = os.path.splitext(paths.episode(e))[1]
                for i, c in enumerate(cuts, 1):
                    write_snippet(paths.episode(e), os.path.join(trash, f"{i:02}-{c.kind}{ext}"),
                                  c.start, c.end)
        except RuntimeError as err:
            result["error"] = str(err)
        result["elapsed_s"] = round(time.monotonic() - t0, 1)
        kept = carry_verdict(previous, result)
        write_json(paths.result(e), result)
        outcome = (f"failed: {result['error']}" if result["error"]
                   else f"{len(result['cuts'])} cut(s), {len(result['plan_notes'])} note(s)")
        say(f"    {outcome} in {result['elapsed_s']:.0f} s" + ("; same cuts, verdict kept" if kept else ""))


def carry_verdict(previous: Result | None, result: Result) -> bool:
    """Keep an earlier verdict when re-matching produced exactly the same cuts: what
    was reviewed is unchanged. Returns whether it was kept."""
    if (previous and previous.get("verdict") and not result["error"] and not previous.get("error")
            and previous.get("cuts") == result["cuts"]):
        result["verdict"], result["notes"] = previous["verdict"], previous.get("notes", "")
        return True
    return False


def describe(result: Result) -> None:
    if result["error"]:
        say(f"  failed: {result['error']}")
        say("  The real pipeline would publish this episode uncut.")
        return
    for kind, ms in result["matches"].items():
        hits = ", ".join(f"{fmt_ts(x['start'])} ({x['score']:.2f})" for x in ms) or "none"
        say(f"  {kind:5} matches: {hits}; best below threshold {result['best_miss'][kind]:.2f}")
    for n in result["plan_notes"]:
        say(f"  note: {n}")
    say(f"  cuts ({len(result['cuts'])}):" if result["cuts"] else "  no cuts")
    for c in result["cuts"]:
        say(f"    {c['kind']:5} {fmt_ts(c['start'])} - {fmt_ts(c['end'])}  ({c['end'] - c['start']:.0f} s)")


def step_review(workdir: str, show: Show, paths: Paths, eps: list[Episode]) -> None:
    def rel(p: str) -> str:
        return os.path.relpath(p, workdir)

    for i, e in enumerate(eps, 1):
        rp = paths.result(e)
        result = current_result(rp)
        if result is None or result["verdict"]:
            continue
        say()
        say(f"[{show.name}] {i}/{len(eps)}  {e.published[:10]}  {e.title}")
        describe(result)
        if result["error"] is None and result["cuts"]:
            cuts = [Cut(**c) for c in result["cuts"]]
            trash = paths.trash_dir(e)
            say("  Listen to (paths relative to the work directory):")
            say("    snippets, each should be all ad, cue to cue:")
            for f in sorted(os.listdir(trash)):
                say(f"      {rel(os.path.join(trash, f))}")
            say(f"    joins in {rel(paths.cut_file(e))}, each show -> show, no ad tail or clipped words:")
            for c, t in zip(cuts, cut_points_in_output(cuts), strict=True):
                say(f"      {fmt_ts(max(t - 8, 0))} - {fmt_ts(t + 8)}  ({c.kind} removed at {fmt_ts(t)})")
        say(f"  Original, to spot-check for missed ads: {rel(paths.episode(e))}")
        key = ask("  Verdict: " + ", ".join(f"[{k}] {v}" for k, v in VERDICTS.items()) + ": ", VERDICTS)
        result["verdict"] = VERDICTS[key]
        result["notes"] = input("  Notes (optional): ").strip()
        write_json(rp, result)


def summary_row(show: Show, e: Episode, r: Result) -> tuple[str, ...]:
    if r["error"]:
        return (show.name, e.published[:10], e.title, "", f"failed: {r['error']}", "",
                r["verdict"] or "(not reviewed)", r["notes"])
    matches = "; ".join(
        f"{k} {len(ms)}" + (f" (min {min(x['score'] for x in ms):.2f}" if ms else " (")
        + f", next {r['best_miss'][k]:.2f})"
        for k, ms in r["matches"].items())
    cuts = ", ".join(f"{c['kind']} {fmt_ts(c['start'])}+{c['end'] - c['start']:.0f}s" for c in r["cuts"])
    return (show.name, e.published[:10], e.title, matches, cuts or "none", " / ".join(r["plan_notes"]),
            r["verdict"] or "(not reviewed)", r["notes"])


def write_summary(workdir: str, shows: Iterable[Show]) -> None:
    rows: list[tuple[str, ...]] = []
    for show in shows:
        paths = Paths(workdir, show)
        if not os.path.exists(paths.selection):
            continue
        for e in without_excluded(show, [Episode(**x) for x in read_json(paths.selection)]):
            r = current_result(paths.result(e))
            if r:
                rows.append(summary_row(show, e, r))
    lines = ["| show | date | episode | matches | cuts | plan notes | verdict | notes |",
             "|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    lines += ["", "matches: count per cue, the lowest matching score, and the best score below "
              "the threshold (the margin)."]
    out = os.path.join(workdir, "summary.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    say()
    say("\n".join(lines))
    say(f"\nWritten to {out}")


def preflight(workdir: str) -> str:
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: matching and cutting need it.")
    toml = os.path.join(workdir, "shows.toml")
    if not os.path.exists(toml):
        os.makedirs(workdir, exist_ok=True)
        with open(toml, "w") as f:
            f.write(SHOWS_TOML_EXAMPLE)
        sys.exit(f"Wrote an example {toml}: fill in your shows, then run this again.")
    return toml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default=os.path.expanduser("~/cue-trial"),
                    help="where shows.toml, audio and results live (default: %(default)s)")
    ap.add_argument("--show", action="append", help="only this show (repeatable)")
    ap.add_argument("--rerun", action="store_true",
                    help="match every episode again, discarding verdicts")
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)
    try:
        shows = load_shows(preflight(workdir))
    except ValueError as e:
        sys.exit(str(e))
    unknown = set(args.show or []) - set(shows)
    if unknown:
        sys.exit(f"Not in shows.toml: {', '.join(sorted(unknown))}")
    selected = [s for s in shows.values() if not args.show or s.name in args.show]

    try:
        for show in selected:
            say(f"\n== {show.name}")
            paths = Paths(workdir, show)
            os.makedirs(paths.root, exist_ok=True)
            try:
                eps = step_select(show, paths)
                step_download(paths, eps)
                step_cues(workdir, show, paths)
                step_run(show, paths, eps, args.rerun)
                step_review(workdir, show, paths, eps)
            except SkipShow:
                say("  skipped")
    except (KeyboardInterrupt, EOFError):
        say("\nStopped. Progress is saved; run again to carry on.")
    write_summary(workdir, shows.values())


if __name__ == "__main__":
    main()
