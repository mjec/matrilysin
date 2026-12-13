"""shows.toml: one table per show, naming its feed, its cue clips and the
settings for matching them and planning cuts. See SHOWS_TOML_EXAMPLE."""

import dataclasses
import os
import re
import tomllib
from collections.abc import Iterable
from typing import Any, cast

from matrilysin.feed import Episode
from matrilysin.match import DEFAULT_THRESH

DEFAULT_RESCUE_THRESH = 0.8
DEFAULT_CLEAR_ZONE = 30
DEFAULT_MIN_GAP = 30
DEFAULT_EPISODES = 5
DEFAULT_START = 3
CUE_KINDS = ("head", "begin", "end", "bumper", "tail")
LIMIT_FOR = {"head": "max_head", "begin": "max_break", "end": "max_break", "bumper": "max_break", "tail": "max_tail"}
SHOW_KEYS = {
    "feed",
    "exclude",
    "thresh",
    "rescue_thresh",
    "clear_zone",
    "min_gap",
    "episodes",
    "keep",
    "start",
    *CUE_KINDS,
    *LIMIT_FOR.values(),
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
# episodes = 5                        # trial: how many to sample
# keep = 10                           # fetch: serve the newest 10 (default: all)
# start = 3                           # fetch: how many to cut on the first run (default: keep, or 3)
# exclude = "best of|trailer"         # skip episodes whose title matches (regex, any case)
"""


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
    keep: int | None = None  # fetch serves the newest keep episodes; None keeps all
    start: int = DEFAULT_START  # how many episodes fetch cuts on a show's first run


def load_shows(path: str) -> dict[str, Show]:  # noqa: PLR0912 -- one check after another
    """Read shows.toml into {name: Show}; paths resolve against its directory."""
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    shows: dict[str, Show] = {}
    for name, table in raw.items():
        where = f"{path}: [{name}]"
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(
                f"{path}: show name {name!r} must be letters, digits, - and _ (it becomes a directory name)"
            )
        if not isinstance(table, dict):
            raise ValueError(f"{where} must be a table")
        t = cast(dict[str, Any], table)
        unknown = sorted(set(t) - SHOW_KEYS)
        if unknown:
            raise ValueError(
                f"{where} has unknown key(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(sorted(SHOW_KEYS))}"
            )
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
        keep = positive_int(t, "keep", where)
        start = positive_int(t, "start", where) or keep or DEFAULT_START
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
            keep=keep,
            start=start,
        )
    return shows


def positive_int(t: dict[str, Any], key: str, where: str) -> int | None:
    """t[key], a whole number above 0, or None if it is not set."""
    if key not in t:
        return None
    value = t[key]
    # bool is an int subclass, and TOML's true would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: {key} {value!r} must be a whole number above 0")
    return value


def without_excluded(show: Show, eps: Iterable[Episode]) -> list[Episode]:
    """eps less those whose title matches the show's exclude regex."""
    return [e for e in eps if not (show.exclude and show.exclude.search(e.title))]
