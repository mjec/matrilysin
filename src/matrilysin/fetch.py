"""Cut each show's new episodes and write the feeds to serve in place of upstream.

One pass, then exit: run it on a timer. For each show in shows.toml it fetches
the feed, then for each episode it hasn't seen before:

  - downloads it, finds its breaks, and writes the cut file under --out;
  - if cutting fails, serves it uncut: a missed ad beats a missing episode;
  - if it doesn't decode, records it as rejected and serves nothing: it isn't
    audio, and could be anything;
  - if the download fails, or this machine can't decode or write (ffmpeg
    missing, a full disk), leaves it for the next run.

A show that fails is logged and skipped, and the pass exits 1 once the other
shows have run.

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

--self-test checks, without touching the network, that this machine can run
it: ffmpeg decodes and cuts, Python's Expat has the fixes feed parsing relies
on, shows.toml loads and its cue clips decode, and --out is writable. It logs
each check and exits 1 if any fails.

    uv run matrilysin fetch --workdir ~/shows --out /srv/feeds \\
        --base-url https://feeds.example/

Needs ffmpeg on PATH.
"""

import argparse
import contextlib
import dataclasses
import datetime
import hashlib
import http.client
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any
from xml.etree import ElementTree
from xml.parsers import expat

from matrilysin.audio import decode, ffmpeg, write_cut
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
from matrilysin.match import RATE, Audio
from matrilysin.plan import keep_segments
from matrilysin.shows import Show, load_shows, without_excluded

STATE_FORMAT = 1
USER_AGENT = "matrilysin-fetch/0.1"

# One state.json entry, by guid: status is served, rejected, skipped, excluded
# or pruned. A served entry also has file, length, duration, cuts, error, and
# item: its upstream XML, to serve once upstream stops listing it. A rejected
# one has error. JSON in and out, so it stays a dict.
Entry = dict[str, Any]
State = dict[str, Entry]


def log(event: str, **fields: object) -> None:
    """One short JSON object per line: syslog cuts long lines."""
    print(json.dumps({"event": event, **fields}, separators=(",", ":")), flush=True)


def error_text(err: Exception) -> str:
    """An error for a log line or state.json. Ours (RuntimeError, from ffmpeg)
    already say what failed; anything else is named by its type."""
    return str(err) if isinstance(err, RuntimeError) else f"{type(err).__name__}: {err}"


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


class DownloadError(Exception):
    """A download that failed, to try again next run."""


def download(url: str, dest: str) -> None:
    """Download url to dest, or raise DownloadError and leave nothing. Not only
    OSError: a bad URL raises http.client.InvalidURL or ValueError, and a cut-off
    response http.client.IncompleteRead."""
    part = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
    except (OSError, http.client.HTTPException, ValueError) as err:
        with contextlib.suppress(FileNotFoundError):
            os.remove(part)
        raise DownloadError(error_text(err)) from err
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
    """Download ep and serve it, cut if it can be.

    Raises DownloadError if the download fails, and OSError if this machine
    can't decode or write (ffmpeg missing, a full disk): both are for the next
    run, and leave nothing behind. If it doesn't decode, it's rejected: it isn't
    audio, and could be anything (a web page, say). If matching or cutting fails
    any other way, it's served uncut: a missed ad beats a missing episode.
    """
    name = served_name(ep)
    src = os.path.join(paths.downloads, name)
    dest = os.path.join(paths.served, name)
    stem, ext = os.path.splitext(dest)
    part = f"{stem}.part{ext}"  # ffmpeg picks the format by extension
    download(ep.url, src)
    try:
        try:
            samples = decode(src)
        except OSError:
            raise  # this machine's problem, not the episode's: try again next run
        except Exception as err:  # it isn't audio we can read, whatever went wrong
            return {"status": "rejected", "episode": dataclasses.asdict(ep), "error": error_text(err)}
        cuts, duration, error = cut_or_copy(src, part, samples, needles, show)
        os.replace(part, dest)
    finally:
        for path in (src, part):
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
    return {
        "status": "served",
        "episode": dataclasses.asdict(ep),
        "file": name,
        "length": os.path.getsize(dest),
        "duration": duration,
        "cuts": cuts,
        "error": error,
    }


def cut_or_copy(
    src: str, part: str, samples: Audio, needles: Needles, show: Show
) -> tuple[list[tuple[float, float]], float | None, str | None]:
    """Write src's cut to part, or src itself if there are no cuts or cutting
    fails. Returns (cuts made, duration if known, why it's uncut)."""
    try:
        found = find_breaks(samples, needles, show)
        if not found.cuts:
            shutil.copyfile(src, part)
            return [], found.duration, None
        keep = keep_segments(found.cuts, found.duration)
        write_cut(src, part, keep)
        return [(c.start, c.end) for c in found.cuts], sum(end - start for start, end in keep), None
    except OSError:
        raise  # this machine's problem, not the episode's: try again next run
    except Exception as err:  # anything this episode trips must not stop the show, run after run
        shutil.copyfile(src, part)
        return [], None, error_text(err)


def log_outcome(show_name: str, guid: str, e: Entry) -> None:
    """Log what cut_episode did with an episode."""
    if e["status"] == "rejected":
        log("rejected", show=show_name, guid=guid, error=e["error"])
    else:
        log("served", show=show_name, guid=guid, cuts=len(e["cuts"]), uncut_because=e["error"])


def run_show(show: Show, workdir: str, out: str, base_url: str) -> None:
    paths = Paths(workdir, out, show.name)
    os.makedirs(paths.downloads, exist_ok=True)
    os.makedirs(paths.served, exist_ok=True)
    state = load_state(paths.state)
    try:
        upstream = fetch_feed(show.feed)
        eps = parse_feed(upstream)
    except (OSError, http.client.HTTPException, ValueError, ElementTree.ParseError) as err:
        log("feed_failed", show=show.name, error=error_text(err))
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
            except DownloadError as err:
                log("download_failed", show=show.name, guid=ep.guid, error=str(err))
                continue
            save_state(paths.state, state)
            log_outcome(show.name, ep.guid, state[ep.guid])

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


# ---------------------------------------------------------------- self-test

Check = tuple[bool, str]  # passed, and what was found


TEST_TONE_S = 4.0
TEST_KEEP = [(0.0, 1.0), (2.0, TEST_TONE_S)]
TEST_SLACK_S = 0.1  # stream copy cuts on packet boundaries


def check_ffmpeg() -> Check:
    """Decode and cut a generated tone, as an episode would be."""
    with tempfile.TemporaryDirectory() as tmp:
        tone, cut = os.path.join(tmp, "tone.wav"), os.path.join(tmp, "cut.wav")
        try:
            ffmpeg("-f", "lavfi", "-i", f"sine=duration={TEST_TONE_S}", tone, context="making a test tone")
            whole = decode(tone).size / RATE
            write_cut(tone, cut, TEST_KEEP)
            kept = decode(cut).size / RATE
        except (OSError, RuntimeError) as err:
            return False, str(err)
    want_kept = sum(end - start for start, end in TEST_KEEP)
    if abs(whole - TEST_TONE_S) > TEST_SLACK_S or abs(kept - want_kept) > TEST_SLACK_S:
        return False, f"a {TEST_TONE_S:g} s tone decoded as {whole:.2f} s, and cut to {want_kept:g} s as {kept:.2f} s"
    return True, "decoded and cut a test tone"


def check_expat(version: tuple[int, int, int] = expat.version_info) -> Check:
    """The Python docs: Expat before 2.7.2 may be open to entity expansion and
    large-token attacks. check_untrusted refuses entity declarations and huge
    feeds, but only Expat 2.6.0 fixed large tokens."""
    found = "expat {}.{}.{}".format(*version)
    if version < (2, 6, 0):
        return False, f"{found}: before 2.6.0, so open to large-token attacks"
    if version < (2, 7, 2):
        return True, f"{found}: before 2.7.2, relying on refusing entities and huge feeds"
    return True, found


def check_shows(workdir: str) -> Check:
    try:
        shows = load_shows(os.path.join(workdir, "shows.toml"))
        for show in shows.values():
            try:
                load_needles(show)
            except RuntimeError as err:
                return False, f"[{show.name}] cue clips: {err}"
    except (OSError, ValueError) as err:
        return False, f"shows.toml: {err}"
    return True, f"{len(shows)} show(s), cue clips decode"


def check_out(out: str) -> Check:
    try:
        with tempfile.NamedTemporaryFile(dir=out):
            pass
    except OSError as err:
        return False, f"--out {out} is not a writable directory: {err.strerror}"
    return True, f"--out {out} is writable"


def self_test(workdir: str, out: str) -> bool:
    """Run every check, log each, and say whether all passed."""
    results = {
        "ffmpeg": check_ffmpeg(),
        "expat": check_expat(),
        "shows": check_shows(workdir),
        "out": check_out(out),
    }
    for name, (ok, detail) in results.items():
        log("self_test", check=name, ok=ok, detail=detail)
    return all(ok for ok, _ in results.values())


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="matrilysin fetch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--workdir", required=True, help="where shows.toml, the cue clips and private state live")
    ap.add_argument("--out", required=True, help="the served directory: SHOW/feed.xml and SHOW/FILE")
    ap.add_argument("--base-url", required=True, help="the URL --out is served at")
    ap.add_argument("--show", action="append", help="only this show (repeatable)")
    ap.add_argument("--self-test", action="store_true", help="check this machine can run it, then exit")
    args = ap.parse_args(argv)

    workdir = os.path.abspath(args.workdir)
    if args.self_test:
        sys.exit(0 if self_test(workdir, os.path.abspath(args.out)) else 1)
    try:
        shows = load_shows(os.path.join(workdir, "shows.toml"))
    except (OSError, ValueError) as err:
        sys.exit(str(err))
    unknown = set(args.show or []) - set(shows)
    if unknown:
        sys.exit(f"Not in shows.toml: {', '.join(sorted(unknown))}")
    failed = False
    for show in shows.values():
        if not args.show or show.name in args.show:
            try:
                run_show(show, workdir, os.path.abspath(args.out), args.base_url)
            except Exception as err:  # one show's failure must not stop the others
                log("show_failed", show=show.name, error=error_text(err))
                failed = True
    if failed:
        sys.exit(1)
