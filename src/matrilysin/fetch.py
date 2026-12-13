"""Cut each show's new episodes and write the feeds to serve in place of upstream.

One pass, then exit: run it on a timer. For each show in shows.toml it fetches
the feed, then for each episode it hasn't seen before:

  - downloads it, finds its breaks, and writes the cut file under --out;
  - if decoding or cutting fails, serves it uncut: a missed ad beats a missing
    episode;
  - if the download fails, leaves it for the next run.

On a show's first run it cuts only the newest `start` episodes and records the
rest as skipped. Episodes the exclude filter matches are recorded as excluded.
Once recorded, an episode is never looked at again, so a changed filter neither
pulls in old episodes nor unpublishes served ones.

Then it deletes served episodes past the newest `keep`, and writes
--out/SHOW/feed.xml (see matrilysin.feed for how the feed is rewritten). The
audio is at --base-url/SHOW/FILE. A served episode stays in the feed after
upstream stops listing it, until keep prunes it.

What it has seen is in --workdir/fetch/SHOW/state.json. Logs are one JSON
object per line on stdout.

    uv run matrilysin fetch --workdir ~/shows --out /srv/feeds \\
        --base-url https://feeds.example/

Needs ffmpeg on PATH.
"""

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any
from xml.etree import ElementTree

from matrilysin.audio import decode, write_cut
from matrilysin.breaks import Needles, find_breaks, load_needles
from matrilysin.feed import (
    MAX_FEED_BYTES,
    Episode,
    Served,
    episode_filename,
    items_by_guid,
    parse_feed,
    rewrite_feed,
)
from matrilysin.plan import keep_segments
from matrilysin.shows import Show, load_shows, without_excluded

STATE_FORMAT = 1
USER_AGENT = "matrilysin-fetch/0.1"

# One state.json entry, by guid: status is served, skipped, excluded or pruned.
# A served entry also has file, length, duration, cuts, error, and item: its
# upstream XML, to serve once upstream stops listing it. JSON in and out, so it
# stays a dict.
Entry = dict[str, Any]
State = dict[str, Entry]


def log(event: str, **fields: object) -> None:
    """One short JSON object per line: syslog cuts long lines."""
    print(json.dumps({"event": event, **fields}, separators=(",", ":")), flush=True)


# ---------------------------------------------------------------- pure logic


def served_name(ep: Episode) -> str:
    """trial's file name, plus a hash of the guid: two episodes with the same
    date and title must not overwrite each other."""
    stem, ext = os.path.splitext(episode_filename(ep))
    return f"{stem}-{hashlib.sha256(ep.guid.encode()).hexdigest()[:8]}{ext}"


def select(show: Show, state: Mapping[str, Entry], eps: Sequence[Episode]) -> tuple[list[Episode], dict[str, str]]:
    """The episodes to cut this run, newest first, and {guid: status} for those
    to record without cutting. eps are the feed's, newest first."""
    unseen = [e for e in eps if e.guid not in state]
    kept = without_excluded(show, unseen)
    marks = {e.guid: "excluded" for e in unseen if e not in kept}
    if state:
        return kept, marks
    marks.update({e.guid: "skipped" for e in kept[show.start :]})
    return kept[: show.start], marks


def to_prune(show: Show, state: Mapping[str, Entry]) -> list[str]:
    """The guids of served episodes older than the newest show.keep."""
    if show.keep is None:
        return []
    served = [g for g, e in state.items() if e["status"] == "served"]
    served.sort(key=lambda g: datetime.datetime.fromisoformat(state[g]["episode"]["published"]), reverse=True)
    return served[show.keep :]


def served(state: Mapping[str, Entry], base_url: str, show_name: str) -> dict[str, Served]:
    """What rewrite_feed needs for each served episode."""
    base = base_url.rstrip("/")
    return {
        g: Served(
            url=f"{base}/{urllib.parse.quote(show_name)}/{urllib.parse.quote(e['file'])}",
            length=e["length"],
            duration=e["duration"],
            item=e["item"].encode() if e.get("item") else None,
        )
        for g, e in state.items()
        if e["status"] == "served"
    }


# ---------------------------------------------------------------- files and network


@dataclasses.dataclass(frozen=True)
class Paths:
    workdir: str
    out: str
    show: str

    @property
    def private(self) -> str:
        return os.path.join(self.workdir, "fetch", self.show)

    @property
    def state(self) -> str:
        return os.path.join(self.private, "state.json")

    @property
    def downloads(self) -> str:
        return os.path.join(self.private, "downloads")

    @property
    def served(self) -> str:
        return os.path.join(self.out, self.show)


def fetch_feed(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        # One byte over the cap is enough for parse_feed to refuse it.
        return r.read(MAX_FEED_BYTES + 1)


def download(url: str, dest: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    part = dest + ".part"
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    os.replace(part, dest)


def write_atomically(path: str, data: bytes) -> None:
    part = path + ".part"
    with open(part, "wb") as f:
        f.write(data)
    os.replace(part, path)


def load_state(path: str) -> State:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    if saved.get("format") != STATE_FORMAT:
        raise ValueError(f"{path}: state format {saved.get('format')!r}, expected {STATE_FORMAT}")
    episodes: State = saved["episodes"]
    return episodes


def save_state(path: str, state: State) -> None:
    data = json.dumps({"format": STATE_FORMAT, "episodes": state}, indent=1, sort_keys=True)
    write_atomically(path, data.encode())


# ---------------------------------------------------------------- steps


def cut_episode(ep: Episode, show: Show, needles: Needles, paths: Paths) -> Entry:
    """Download ep and serve it, cut if it can be. Raises OSError if the
    download fails; anything after that serves the episode uncut."""
    name = served_name(ep)
    src = os.path.join(paths.downloads, name)
    download(ep.url, src)
    dest = os.path.join(paths.served, name)
    stem, ext = os.path.splitext(dest)
    part = f"{stem}.part{ext}"  # ffmpeg picks the format by extension
    cuts: list[tuple[float, float]] = []
    error = None
    try:
        found = find_breaks(decode(src), needles, show)
        cuts = [(c.start, c.end) for c in found.cuts]
        if cuts:
            keep = keep_segments(found.cuts, found.duration)
            write_cut(src, part, keep)
            duration: float | None = sum(end - start for start, end in keep)
        else:
            shutil.copyfile(src, part)
            duration = found.duration
    except RuntimeError as err:
        shutil.copyfile(src, part)
        cuts, duration, error = [], None, str(err)
    os.replace(part, dest)
    os.remove(src)
    return {
        "status": "served",
        "episode": dataclasses.asdict(ep),
        "file": name,
        "length": os.path.getsize(dest),
        "duration": duration,
        "cuts": cuts,
        "error": error,
    }


def run_show(show: Show, workdir: str, out: str, base_url: str) -> None:
    paths = Paths(workdir, out, show.name)
    os.makedirs(paths.downloads, exist_ok=True)
    os.makedirs(paths.served, exist_ok=True)
    state = load_state(paths.state)
    try:
        upstream = fetch_feed(show.feed)
        eps = parse_feed(upstream)
    except (OSError, ValueError, ElementTree.ParseError) as err:
        log("feed_failed", show=show.name, error=str(err))
        return

    todo, marks = select(show, state, eps)
    by_guid = {e.guid: e for e in eps}
    for guid, status in marks.items():
        state[guid] = {"status": status, "episode": dataclasses.asdict(by_guid[guid])}
    if marks:
        log("recorded", show=show.name, **{s: sum(v == s for v in marks.values()) for s in set(marks.values())})
    save_state(paths.state, state)

    if todo:
        try:
            needles = load_needles(show)
        except RuntimeError as err:
            log("cues_failed", show=show.name, error=str(err))
            return
        for ep in todo:
            try:
                state[ep.guid] = cut_episode(ep, show, needles, paths)
            except OSError as err:
                log("download_failed", show=show.name, guid=ep.guid, error=str(err))
                continue
            save_state(paths.state, state)
            e = state[ep.guid]
            log("served", show=show.name, guid=ep.guid, cuts=len(e["cuts"]), uncut_because=e["error"])

    # Keep each served item as upstream lists it now, for when it stops.
    for guid, item in items_by_guid(upstream).items():
        if state.get(guid, {}).get("status") == "served":
            state[guid]["item"] = item.decode()

    for guid in to_prune(show, state):
        file = os.path.join(paths.served, state[guid]["file"])
        if os.path.exists(file):
            os.remove(file)
        state[guid] = {"status": "pruned", "episode": state[guid]["episode"]}
        log("pruned", show=show.name, guid=guid)
    save_state(paths.state, state)

    write_atomically(os.path.join(paths.served, "feed.xml"), rewrite_feed(upstream, served(state, base_url, show.name)))
    log("feed_written", show=show.name, episodes=sum(e["status"] == "served" for e in state.values()))


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="matrilysin fetch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--workdir", required=True, help="where shows.toml, the cue clips and private state live")
    ap.add_argument("--out", required=True, help="the served directory: SHOW/feed.xml and SHOW/FILE")
    ap.add_argument("--base-url", required=True, help="the URL --out is served at")
    ap.add_argument("--show", action="append", help="only this show (repeatable)")
    args = ap.parse_args(argv)

    workdir = os.path.abspath(args.workdir)
    try:
        shows = load_shows(os.path.join(workdir, "shows.toml"))
    except (OSError, ValueError) as err:
        sys.exit(str(err))
    unknown = set(args.show or []) - set(shows)
    if unknown:
        sys.exit(f"Not in shows.toml: {', '.join(sorted(unknown))}")
    for show in shows.values():
        if not args.show or show.name in args.show:
            run_show(show, workdir, os.path.abspath(args.out), args.base_url)
