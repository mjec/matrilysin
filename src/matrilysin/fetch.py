"""Cut each show's new episodes and write the feeds to serve in place of upstream.

One pass, then exit: run it on a timer. For each show in shows.toml it fetches
the feed, then for each episode it hasn't seen before:

  - downloads it, finds its breaks, and writes the cut file under --out;
  - if its URL can't be fetched, it's over 1 GiB, or ffprobe finds it isn't an
    MP3, MP4, AAC or Ogg file with audio in it, records it as rejected and
    serves nothing: it could be anything;
  - if decoding or cutting fails, or it runs past 6 hours, serves it uncut: a
    missed ad beats a missing episode;
  - if the download fails or takes over 30 minutes, records it as failing and
    tries again next run, until it has failed for a week: then it's rejected;
  - if this machine can't probe, decode or write (ffmpeg missing, a full
    disk), leaves it for the next run.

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
it: ffprobe and ffmpeg probe, decode and cut, Python's Expat has the fixes feed
parsing relies on, shows.toml loads and its cue clips decode, and --out is
writable. It logs each check and exits 1 if any fails.

    uv run matrilysin fetch --workdir ~/shows --out /srv/feeds \\
        --base-url https://feeds.example/

Needs ffmpeg and ffprobe on PATH.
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
import time
import traceback
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any, BinaryIO
from xml.etree import ElementTree
from xml.parsers import expat

from matrilysin.audio import EPISODE_FORMATS, NotAudioError, check_audio, decode, ffmpeg, write_cut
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
from matrilysin.match import RATE
from matrilysin.plan import keep_segments
from matrilysin.shows import Show, load_shows, without_excluded

STATE_FORMAT = 1
USER_AGENT = "matrilysin-fetch/0.1"
MAX_LOG_LINE = 1024  # bytes, with the newline: AGENTS.md's limit

# Six hours is a generous episode. Decoded, that's 8 kHz int16, ~58 MB an hour;
# downloaded, 6 hours at 320 kbit/s is ~860 MB.
MAX_EPISODE_S = 6 * 3600
MAX_EPISODE_BYTES = 1024**3
# The socket timeout is per read, so a server trickling bytes never trips it.
DOWNLOAD_DEADLINE_S = 30 * 60
DOWNLOAD_CHUNK = 1024 * 1024
DECODE_TIMEOUT_S = 15 * 60  # a 6-hour MP3 decodes in a couple of minutes
# A download that trickles to the deadline holds the pass up 30 minutes a run.
# A week, not a count of runs, so it doesn't depend on the timer; a run whose
# feed fetch fails never tries, so the network being down doesn't use it up.
GIVE_UP_AFTER = datetime.timedelta(days=7)

# One state.json entry, by guid: status is served, rejected, failing, skipped,
# excluded or pruned. A served entry also has file, length, duration, cuts,
# error, and item: its upstream XML, to serve once upstream stops listing it. A
# rejected one has error; a failing one, since (when it first failed) and error.
# JSON in and out, so it stays a dict.
Entry = dict[str, Any]
State = dict[str, Entry]


def log(event: str, **fields: object) -> None:
    """One short JSON object per line: syslog cuts long lines, and a cut line
    is no longer JSON. Strings from upstream (a guid, ffmpeg's error) can be
    any length, so the longest is halved, marked with an ellipsis, until the
    line fits MAX_LOG_LINE."""
    entry: dict[str, object] = {"event": event, **fields}
    line = json.dumps(entry, separators=(",", ":"))
    while len(line) + 1 > MAX_LOG_LINE:  # json.dumps escapes to ASCII: one byte a character
        longest = max((k for k, v in entry.items() if isinstance(v, str)), key=lambda k: len(str(entry[k])))
        text = str(entry[longest])
        if len(text) <= 1:
            break  # nothing left to cut: too many fields, which is ours to fix
        entry[longest] = text[: len(text) // 2] + "\u2026"
        line = json.dumps(entry, separators=(",", ":"))
    print(line, flush=True)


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
    if not state:
        marks.update({e.guid: "skipped" for e in kept[show.start :]})
        kept = kept[: show.start]
    todo = {e.guid for e in kept} | {g for g, e in state.items() if e["status"] == "failing"}
    return [e for e in eps if e.guid in todo], marks


def download_failed(prev: Entry | None, ep: Episode, error: str, now: datetime.datetime) -> Entry:
    """The entry for ep after its download failed with error: failing, or
    rejected once it has been failing for GIVE_UP_AFTER. prev is its entry
    before this run, if it had one."""
    since = prev["since"] if prev and prev["status"] == "failing" else now.isoformat()
    if now - datetime.datetime.fromisoformat(since) >= GIVE_UP_AFTER:
        return {
            "status": "rejected",
            "episode": dataclasses.asdict(ep),
            "error": f"failing since {since}, giving up: {error}",
        }
    return {"status": "failing", "episode": dataclasses.asdict(ep), "since": since, "error": error}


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


class UnfetchableError(DownloadError):
    """A download that would fail the same way every time: reject the episode."""


class TooLargeError(UnfetchableError):
    """A download past MAX_EPISODE_BYTES: no episode is that large."""


def download(url: str, dest: str) -> None:
    """Download url to dest, or raise DownloadError and leave nothing.

    A URL urllib can't use (http.client.InvalidURL, or ValueError) raises
    UnfetchableError, as does a download past MAX_EPISODE_BYTES (TooLargeError).
    Anything else is DownloadError, to try again: not only OSError, but a
    cut-off response (http.client.IncompleteRead), or DOWNLOAD_DEADLINE_S passing.
    """
    part = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
            copy_capped(r, f)
    except (OSError, http.client.HTTPException, ValueError, DownloadError) as err:
        with contextlib.suppress(FileNotFoundError):
            os.remove(part)
        if isinstance(err, DownloadError):
            raise
        if isinstance(err, (http.client.InvalidURL, ValueError)):
            raise UnfetchableError(error_text(err)) from err
        raise DownloadError(error_text(err)) from err
    os.replace(part, dest)


def copy_capped(r: Any, f: BinaryIO) -> None:
    """Copy response r to f, within MAX_EPISODE_BYTES and DOWNLOAD_DEADLINE_S,
    and all of it: a truncated MP3 still decodes, so it would be served short.
    read1, not read: read(n) waits for all n bytes, so a trickle would hold it
    far past the deadline."""
    declared: int | None = r.length  # what's left to read, so take it first
    if declared is not None and declared > MAX_EPISODE_BYTES:
        raise TooLargeError(f"{declared} bytes declared, over the {MAX_EPISODE_BYTES} allowed")
    deadline = time.monotonic() + DOWNLOAD_DEADLINE_S
    size = 0
    while chunk := r.read1(DOWNLOAD_CHUNK):
        size += len(chunk)
        if size > MAX_EPISODE_BYTES:
            raise TooLargeError(f"over the {MAX_EPISODE_BYTES} bytes allowed")
        f.write(chunk)
        if time.monotonic() > deadline:
            raise DownloadError(f"past the {DOWNLOAD_DEADLINE_S} s deadline, {size} bytes in")
    if declared is not None and size < declared:
        raise DownloadError(f"cut off at {size} of {declared} bytes")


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
    can't probe, decode or write (ffmpeg missing, a full disk, the OOM killer):
    both are for the next run, and leave nothing behind.

    It's rejected, and never served, if it's unfetchable (a bad URL, too large)
    or ffprobe finds it isn't an episode's audio: it could be anything (a web
    page, say). Past the probe it's audio, so if decoding, matching or cutting
    fails any other way, it's served uncut: a missed ad beats a missing episode.
    """
    name = served_name(ep)
    src = os.path.join(paths.downloads, name)
    dest = os.path.join(paths.served, name)
    stem, ext = os.path.splitext(dest)
    part = f"{stem}.part{ext}"  # ffmpeg picks the format by extension
    try:
        download(ep.url, src)
    except UnfetchableError as err:
        return {"status": "rejected", "episode": dataclasses.asdict(ep), "error": str(err)}
    try:
        try:
            check_audio(src)
        except NotAudioError as err:
            return {"status": "rejected", "episode": dataclasses.asdict(ep), "error": str(err)}
        cuts, duration, error = cut_or_copy(src, part, needles, show)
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
    src: str, part: str, needles: Needles, show: Show
) -> tuple[list[tuple[float, float]], float | None, str | None]:
    """Write src's cut to part, or src itself if there are no cuts or decoding
    or cutting fails. Returns (cuts made, duration if known, why it's uncut)."""
    try:
        samples = decode(src, max_seconds=MAX_EPISODE_S, timeout=DECODE_TIMEOUT_S, formats=EPISODE_FORMATS)
        found = find_breaks(samples, needles, show)
        if not found.cuts:
            shutil.copyfile(src, part)
            return [], found.duration, None
        keep = keep_segments(found.cuts, found.duration)
        write_cut(src, part, keep, formats=EPISODE_FORMATS)
        return [(c.start, c.end) for c in found.cuts], sum(end - start for start, end in keep), None
    except OSError:
        raise  # this machine's problem, not the episode's: try again next run
    except Exception as err:  # anything this episode trips must not stop the show, run after run
        shutil.copyfile(src, part)
        return [], None, error_text(err)


def log_outcome(show_name: str, guid: str, e: Entry) -> None:
    """Log what cut_episode or download_failed did with an episode."""
    if e["status"] == "rejected":
        log("rejected", show=show_name, guid=guid, error=e["error"])
    elif e["status"] == "failing":
        log("download_failed", show=show_name, guid=guid, since=e["since"], error=e["error"])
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
                now = datetime.datetime.now(datetime.UTC)
                state[ep.guid] = download_failed(state.get(ep.guid), ep, str(err), now)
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
    """Probe, decode and cut a generated tone, as an episode would be. M4A,
    since every ffmpeg build has its AAC encoder."""
    with tempfile.TemporaryDirectory() as tmp:
        tone, cut = os.path.join(tmp, "tone.m4a"), os.path.join(tmp, "cut.m4a")
        try:
            ffmpeg(
                "-f", "lavfi", "-i", f"sine=duration={TEST_TONE_S}", "-c:a", "aac", tone, context="making a test tone"
            )
            check_audio(tone)
            whole = decode(tone).size / RATE
            write_cut(tone, cut, TEST_KEEP)
            kept = decode(cut).size / RATE
        except (OSError, RuntimeError, NotAudioError) as err:
            return False, error_text(err)
    want_kept = sum(end - start for start, end in TEST_KEEP)
    if abs(whole - TEST_TONE_S) > TEST_SLACK_S or abs(kept - want_kept) > TEST_SLACK_S:
        return False, f"a {TEST_TONE_S:g} s tone decoded as {whole:.2f} s, and cut to {want_kept:g} s as {kept:.2f} s"
    return True, "probed, decoded and cut a test tone"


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
                traceback.print_exc()  # to stderr: where, which the log line has no room for
                failed = True
    if failed:
        sys.exit(1)
