"""config.toml: the shows, each naming its feed (or a directory of its audio
files), its cue clips, its ad clips and the settings for matching them and planning cuts;
[defaults] for the settings they share; and [fetch] for the fetcher's limits.
See CONFIG_TOML_EXAMPLE."""

import dataclasses
import os
import re
import tomllib
from collections.abc import Iterable
from importlib import resources
from typing import Any, cast

from matrilysin import net
from matrilysin.feed import Episode, xml_safe
from matrilysin.match import DEFAULT_THRESH
from matrilysin.plan import MERGE_GAP

CONFIG_FILE = "config.toml"
DEFAULT_RESCUE_THRESH = 0.8
DEFAULT_CLEAR_ZONE = 30
DEFAULT_MIN_GAP = 30
DEFAULT_EPISODES = 5
DEFAULT_START = 3
CUE_KINDS = ("head", "begin", "end", "bumper", "tail")
LIMIT_FOR = {"head": "max_head", "begin": "max_break", "end": "max_break", "bumper": "max_break", "tail": "max_tail"}
# What [defaults] may set: everything but what is one show's own, which is its
# feed or dir, its cue clips, its ads and its cover.
SHARED_KEYS = {
    "exclude",
    "thresh",
    "rescue_thresh",
    "clear_zone",
    "min_gap",
    "merge_gap",
    "episodes",
    "keep",
    "start",
    "feed_title",
    "feed_author",
    "feed_overlay",
    *LIMIT_FOR.values(),
}
SOURCE_KEYS = ("feed", "dir")  # a show has one: where its episodes come from
SHOW_KEYS = {*SOURCE_KEYS, *CUE_KINDS, *SHARED_KEYS, "ads", "feed_image"}
NO_OVERLAY = "none"
# feed_overlay's built-in images, by name: ./NAME is a file called that. They
# go on a backdrop, as they're drawn to be seen on any cover.
OVERLAYS = {"matrilysin": str(resources.files("matrilysin") / "matrilysin.png")}
TABLES = ("defaults", "fetch", "shows")
# [fetch]'s keys, in the units people think in, and what each is in Limits.
FETCH_KEYS = {
    "max_episode_hours": ("max_episode_s", 3600),
    "max_episode_mb": ("max_episode_bytes", 1024**2),
    "download_minutes": ("download_deadline_s", 60),
}

CONFIG_TOML_EXAMPLE = """\
# Settings every show shares unless it sets its own: any show setting but its
# feed or dir, cue clips, ads and feed_image.
[defaults]
# thresh = 0.8              # minimum similarity for a cue match
# rescue_thresh = 0.8       # for the show-distant quarter of a begin/end that completes a break
# clear_zone = 30           # seconds after the head and before the tail with no begin/end
# min_gap = 30              # shortest break, and the space every begin/end bumper needs
# merge_gap = 5             # matches closer than this are one bumper; under min_gap
# episodes = 5              # trial: how many to sample
# keep = 10                 # fetch: serve the newest 10 (default: all)
# start = 3                 # fetch: how many to cut on the first run (default: keep, or 3)
# exclude = "best of|trailer"  # skip episodes whose title matches (regex, any case)
# feed_title = "%s via matrilysin"  # fetch: the served feed's title; %s is the original
# feed_author = "%s via matrilysin" # fetch: its author, likewise
# feed_overlay = "matrilysin" # fetch: goes in its cover's corner: our logo, or an image's path

# The fetcher's limits. An episode past either size is rejected, unless it's
# only too long to cut, when it's served uncut. A download past its time is
# tried again next run.
[fetch]
# max_episode_hours = 6
# max_episode_mb = 1024
# download_minutes = 30

# One table per show, [shows.NAME]. Paths are relative to this file. Each cue
# is optional, but begin and end go together, and each cue needs its limit
# (seconds, with slack). A show whose breaks open and close with the same sting
# has one clip for both, bumper = "cues/show-bumper.wav" (with max_break), and
# needs begin or end only for a break that opens or closes differently.
# max_tail without a tail clip lets a break still open at the end run to the
# end of the file.
# For ads with no cue around them: ads = "cues/show-ads" is a directory of
# clips, each a whole ad, cut wherever all of it plays. It needs no limit.
[shows.money-stuff]
feed = "https://example.com/feed.rss"  # or dir = "inbox/money-stuff": its audio files
head = "cues/money-stuff-head.wav"    # pre-roll: start of file to this cue
max_head = 180
begin = "cues/money-stuff-begin.wav"  # mid-roll: begin cue to end cue
end = "cues/money-stuff-end.wav"
max_break = 400
tail = "cues/money-stuff-tail.wav"    # post-roll: this cue to end of file
max_tail = 240
"""


@dataclasses.dataclass(frozen=True)
class Show:
    name: str
    feed: str | None  # the feed's URL, or None for a dir show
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
    merge_gap: float = MERGE_GAP  # matches closer than this are one bumper
    ads: str | None = None  # absolute: a directory of whole ads to cut
    dir: str | None = None  # absolute: the directory of audio files a show has in place of a feed
    feed_title: str | None = None  # the served feed's, as feed.Relabel takes it; None leaves upstream's
    feed_author: str | None = None
    feed_image: str | None = None  # absolute: the served feed's cover; None leaves upstream's
    feed_overlay: str | None = None  # absolute: an image for the cover's corner
    overlay_backdrop: bool = False  # whether it goes on a backdrop: ours do, yours don't


@dataclasses.dataclass(frozen=True)
class Limits:
    """What fetch allows an episode: [fetch], in seconds and bytes."""

    max_episode_s: float = 6 * 3600  # 8 kHz int16 decodes to ~58 MB an hour
    max_episode_bytes: int = net.MAX_EPISODE_BYTES
    download_deadline_s: float = net.DOWNLOAD_DEADLINE_S

    @property
    def decode_timeout_s(self) -> float:
        """A 6-hour MP3 decodes in a couple of minutes; this allows 15."""
        return self.max_episode_s / 24


@dataclasses.dataclass(frozen=True)
class Config:
    shows: dict[str, Show]
    limits: Limits = Limits()


def find_config(workdir: str) -> str:
    """workdir's config.toml. Raises ValueError if there's only the shows.toml
    it replaced: reading that as no shows would quietly do nothing."""
    path = os.path.join(workdir, CONFIG_FILE)
    old = os.path.join(workdir, "shows.toml")
    if not os.path.exists(path) and os.path.exists(old):
        raise ValueError(
            f"{old}: matrilysin now reads {CONFIG_FILE}. Rename it, and move each show's table under "
            "shows: [NAME] becomes [shows.NAME]."
        )
    return path


def load_config(path: str) -> Config:
    """Read config.toml; cue paths resolve against its directory."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = [k for k in raw if k not in TABLES]
    if unknown:
        raise ValueError(
            f"{path}: unknown table(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(TABLES)}. "
            f"A show goes under shows: [shows.{unknown[0]}]"
        )
    defaults = table(raw.get("defaults", {}), f"{path}: [defaults]", SHARED_KEYS)
    settings(defaults, f"{path}: [defaults]")  # a bad default is its own error, show or no show
    shows = table(raw.get("shows", {}), f"{path}: [shows]", None)
    base = os.path.dirname(os.path.abspath(path))
    return Config(
        shows={name: show(name, t, defaults, base, path) for name, t in shows.items()},
        limits=limits(table(raw.get("fetch", {}), f"{path}: [fetch]", set(FETCH_KEYS)), f"{path}: [fetch]"),
    )


def limits(t: dict[str, Any], where: str) -> Limits:
    """[fetch] as Limits: each key converted from its unit, the rest defaults."""
    fields: dict[str, Any] = {}
    for key, value in t.items():
        # bool is an int subclass, and TOML's true would otherwise pass as 1.
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ValueError(f"{where}: {key} {value!r} must be a number above 0")
        field, unit = FETCH_KEYS[key]
        fields[field] = value * unit
    if "max_episode_bytes" in fields:
        fields["max_episode_bytes"] = int(fields["max_episode_bytes"])
    return Limits(**fields)


def table(value: object, where: str, allowed: set[str] | None) -> dict[str, Any]:
    """value as a TOML table, with only allowed keys (if given)."""
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a table")
    t = cast(dict[str, Any], value)
    unknown = sorted(set(t) - allowed) if allowed is not None else []
    if unknown:
        raise ValueError(
            f"{where} has unknown key(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(sorted(allowed or ()))}"
        )
    return t


def show(name: str, value: object, defaults: dict[str, Any], base: str, path: str) -> Show:
    where = f"{path}: [shows.{name}]"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError(f"{path}: show name {name!r} must be letters, digits, - and _ (it becomes a directory name)")
    t = {**defaults, **table(value, where, SHOW_KEYS)}
    sources = [k for k in SOURCE_KEYS if k in t]
    if not sources:
        raise ValueError(f"{where} is missing required key 'feed' or 'dir'")
    if len(sources) > 1:
        raise ValueError(f"{where} takes either 'feed' or 'dir', not both")
    for k in sources:
        if not isinstance(t[k], str):
            raise ValueError(f"{where}: {k} {t[k]!r} must be a string")
    kinds = [k for k in CUE_KINDS if k in t]
    ads = file_path(t, "ads", where)
    if not kinds and ads is None:
        raise ValueError(f"{where} needs at least one cue: {', '.join(CUE_KINDS)}; or 'ads'")
    if ("begin" in t) != ("end" in t) and "bumper" not in t:
        raise ValueError(f"{where}: 'begin' and 'end' go together, unless there is a 'bumper'")
    for k in kinds:
        if LIMIT_FOR[k] not in t:
            raise ValueError(f"{where}: {k!r} needs {LIMIT_FOR[k]!r}")
    shared = settings(t, where)
    if shared["feed_overlay"] is not None:
        shared["feed_overlay"] = os.path.join(base, shared["feed_overlay"])
    image = file_path(t, "feed_image", where)
    return Show(
        name=name,
        feed=t.get("feed"),
        dir=os.path.join(base, t["dir"]) if "dir" in t else None,
        cues={k: os.path.join(base, t[k]) for k in kinds},
        ads=os.path.join(base, ads) if ads is not None else None,
        feed_image=os.path.join(base, image) if image is not None else None,
        **shared,
    )


def settings(t: dict[str, Any], where: str) -> dict[str, Any]:
    """The shared settings in t, checked, with defaults for the rest: Show's
    fields but name, feed, dir, cues, ads and feed_image. feed_overlay may still be
    relative to config.toml."""
    overlay = file_path(t, "feed_overlay", where)
    thresh = float(t.get("thresh", DEFAULT_THRESH))
    rescue_thresh = float(t.get("rescue_thresh", DEFAULT_RESCUE_THRESH))
    for key, value in (("thresh", thresh), ("rescue_thresh", rescue_thresh)):
        if not 0 < value <= 1:
            raise ValueError(f"{where}: {key} {value} must be above 0 and at most 1")
    min_gap = float(t.get("min_gap", DEFAULT_MIN_GAP))
    if min_gap <= 0:
        raise ValueError(f"{where}: min_gap {min_gap} must be above 0")
    merge_gap = float(t.get("merge_gap", MERGE_GAP))
    if merge_gap < 0:
        raise ValueError(f"{where}: merge_gap {merge_gap} must be at least 0")
    # Matches closer than min_gap are dropped as crowded, leaving the audio in;
    # merged instead, they would make one bumper that can cut.
    if merge_gap >= min_gap:
        raise ValueError(f"{where}: merge_gap {merge_gap} must be less than min_gap {min_gap:g}")
    exclude_text = t.get("exclude")
    exclude = None
    if exclude_text is not None:
        try:
            exclude = re.compile(exclude_text, re.IGNORECASE)
        except (re.error, TypeError) as err:
            raise ValueError(f"{where}: exclude {exclude_text!r} is not a valid regex: {err}") from None
    keep = positive_int(t, "keep", where)
    return {
        "max_head": t.get("max_head"),
        "max_break": t.get("max_break"),
        "max_tail": t.get("max_tail"),
        "thresh": thresh,
        "rescue_thresh": rescue_thresh,
        "clear_zone": float(t.get("clear_zone", DEFAULT_CLEAR_ZONE)),
        "min_gap": min_gap,
        "merge_gap": merge_gap,
        "episodes": int(t.get("episodes", DEFAULT_EPISODES)),
        "exclude": exclude,
        "keep": keep,
        "start": positive_int(t, "start", where) or keep or DEFAULT_START,
        "feed_title": feed_text(t, "feed_title", where),
        "feed_author": feed_text(t, "feed_author", where),
        "feed_overlay": None if overlay in (None, NO_OVERLAY) else OVERLAYS.get(overlay, overlay),
        "overlay_backdrop": overlay in OVERLAYS,
    }


def file_path(t: dict[str, Any], key: str, where: str) -> str | None:
    """t[key], a path, or None if it is not set."""
    if key not in t:
        return None
    value = t[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: {key} {value!r} must be a path")
    return value


def feed_text(t: dict[str, Any], key: str, where: str) -> str | None:
    """t[key], text to put in a feed, or None if it is not set."""
    if key not in t:
        return None
    value = t[key]
    if not isinstance(value, str) or not value.strip() or not xml_safe(value):
        raise ValueError(f"{where}: {key} {value!r} must be text, not blank and with no control characters")
    return value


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
