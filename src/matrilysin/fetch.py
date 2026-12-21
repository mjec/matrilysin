"""Cut each show's new episodes and write the feeds to serve in place of upstream.

One pass, then exit: run it on a timer. For each show in config.toml it fetches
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

The sizes and times are the defaults; config.toml's [fetch] can change them.

A show with a dir in place of a feed takes its episodes from the audio files
in that directory (see matrilysin.local): each is "downloaded" by copying it,
and served as above, in a feed made for them. Its files are never deleted.

A show that fails is logged and skipped, and the pass exits 1 once the other
shows have run.

On a show's first run it cuts only the newest `start` episodes and records the
rest as skipped. Episodes the exclude filter matches are recorded as excluded.
Once recorded, an episode is never looked at again, so a changed filter neither
pulls in old episodes nor unpublishes served ones.

Then it deletes served episodes past the newest `keep`, and writes
--out/SHOW/feed.xml (see matrilysin.feed for how the feed is rewritten). The
audio is at --base-url/SHOW/FILE. A served episode stays in the feed after
upstream stops listing it, until keep prunes it. If config.toml says so, the
feed's title and author are reworded, and its cover is ours (see
matrilysin.cover), at --base-url/SHOW/cover-HASH.jpg. A cover that can't be made
is logged, and the last good one served, or else upstream's.

What it has seen is in --workdir/fetch/SHOW/state.json. Logs are one JSON
object per line on stdout. --debug adds each ffmpeg and ffprobe command, on
stderr.

--self-test checks, without touching the network, that this machine can run
it: ffprobe and ffmpeg probe, decode and cut, Python's Expat has the fixes feed
parsing relies on, config.toml loads, its cue clips decode, its cover images
draw and its dirs exist, and --out is writable. It logs each check and exits 1
if any fails.

    uv run matrilysin fetch --workdir ~/shows --out /srv/feeds \\
        --base-url https://feeds.example/

Needs ffmpeg and ffprobe on PATH.
"""

import argparse
import contextlib
import dataclasses
import datetime
import http.client
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Literal, NotRequired, TypedDict, cast
from xml.etree import ElementTree
from xml.parsers import expat

from matrilysin import cover, local
from matrilysin.audio import EPISODE_FORMATS, NotAudioError, check_audio, decode, ffmpeg, write_cut
from matrilysin.breaks import Needles, find_breaks, load_needles
from matrilysin.config import Limits, Show, find_config, load_config, without_excluded
from matrilysin.feed import (
    Episode,
    Relabel,
    Served,
    cover_url,
    episode_filename,
    items_by_guid,
    parse_feed,
    rewrite_feed,
)
from matrilysin.match import RATE
from matrilysin.net import DownloadError, UnfetchableError, download, fetch_feed
from matrilysin.plan import keep_segments

STATE_FORMAT = 1
MAX_LOG_LINE = 1024  # bytes, with the newline: AGENTS.md's limit

# A download that trickles to the deadline holds the pass up that long a run.
# A week, not a count of runs, so it doesn't depend on the timer; a run whose
# feed fetch fails never tries, so the network being down doesn't use it up.
GIVE_UP_AFTER = datetime.timedelta(days=7)

# state.json: an entry for each episode, by guid, told apart by status.


class EpisodeRecord(TypedDict):
    """feed.Episode, as JSON."""

    guid: str
    title: str
    published: str
    url: str


class ServedEntry(TypedDict):
    status: Literal["served"]
    episode: EpisodeRecord
    file: str  # under --out/SHOW
    length: int  # bytes
    duration: float | None  # seconds, if decoding got that far
    cuts: Sequence[Sequence[float]]  # (start, end) of each, in the original
    error: str | None  # why it's uncut
    item: NotRequired[str]  # its upstream XML, to serve once upstream drops it


class RejectedEntry(TypedDict):
    status: Literal["rejected"]
    episode: EpisodeRecord
    error: str


class FailingEntry(TypedDict):
    status: Literal["failing"]
    episode: EpisodeRecord
    since: str  # when its download first failed, ISO 8601
    error: str  # the latest failure


Mark = Literal["skipped", "excluded", "pruned"]


class MarkedEntry(TypedDict):
    status: Mark
    episode: EpisodeRecord


Outcome = ServedEntry | RejectedEntry | FailingEntry  # of trying to serve one
Entry = Outcome | MarkedEntry
State = dict[str, Entry]


def record(ep: Episode) -> EpisodeRecord:
    return {"guid": ep.guid, "title": ep.title, "published": ep.published, "url": ep.url}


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


def select(show: Show, state: Mapping[str, Entry], eps: Sequence[Episode]) -> tuple[list[Episode], dict[str, Mark]]:
    """The episodes to cut this run, newest first, and {guid: status} for those
    to record without cutting. eps are the feed's, newest first."""
    unseen = [e for e in eps if e.guid not in state]
    kept = without_excluded(show, unseen)
    marks: dict[str, Mark] = {e.guid: "excluded" for e in unseen if e not in kept}
    if not state:
        marks.update({e.guid: "skipped" for e in kept[show.start :]})
        kept = kept[: show.start]
    todo = {e.guid for e in kept} | {g for g, e in state.items() if e["status"] == "failing"}
    return [e for e in eps if e.guid in todo], marks


def download_failed(
    prev: Entry | None, ep: Episode, error: str, now: datetime.datetime
) -> FailingEntry | RejectedEntry:
    """The entry for ep after its download failed with error: failing, or
    rejected once it has been failing for GIVE_UP_AFTER. prev is its entry
    before this run, if it had one."""
    since = prev["since"] if prev is not None and prev["status"] == "failing" else now.isoformat()
    if now - datetime.datetime.fromisoformat(since) >= GIVE_UP_AFTER:
        return {
            "status": "rejected",
            "episode": record(ep),
            "error": f"failing since {since}, giving up: {error}",
        }
    return {"status": "failing", "episode": record(ep), "since": since, "error": error}


def to_prune(show: Show, state: Mapping[str, Entry]) -> list[str]:
    """The guids of served episodes older than the newest show.keep."""
    if show.keep is None:
        return []
    served = [g for g, e in state.items() if e["status"] == "served"]
    served.sort(key=lambda g: datetime.datetime.fromisoformat(state[g]["episode"]["published"]), reverse=True)
    return served[show.keep :]


def served_url(base_url: str, show_name: str, file: str) -> str:
    return f"{base_url.rstrip('/')}/{urllib.parse.quote(show_name)}/{urllib.parse.quote(file)}"


def served(state: Mapping[str, Entry], base_url: str, show_name: str) -> dict[str, Served]:
    """What rewrite_feed needs for each served episode."""
    return {
        g: Served(
            url=served_url(base_url, show_name, e["file"]),
            length=e["length"],
            duration=e["duration"],
            item=e["item"].encode() if "item" in e else None,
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
    def art(self) -> str:
        return os.path.join(self.private, "art")

    @property
    def served(self) -> str:
        return os.path.join(self.out, self.show)


def write_atomically(path: str, data: bytes) -> None:
    part = path + ".part"
    with open(part, "wb") as f:
        f.write(data)
    os.replace(part, path)


def load_state(path: str) -> State:
    """state.json, as save_state wrote it: JSON comes in untyped, so it's taken
    on trust, as a file only fetch writes."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        saved = json.load(f)
    if saved.get("format") != STATE_FORMAT:
        raise ValueError(f"{path}: state format {saved.get('format')!r}, expected {STATE_FORMAT}")
    return cast(State, saved["episodes"])


def save_state(path: str, state: State) -> None:
    data = json.dumps({"format": STATE_FORMAT, "episodes": state}, indent=1, sort_keys=True)
    write_atomically(path, data.encode())


# ---------------------------------------------------------------- steps


def cut_episode(ep: Episode, show: Show, needles: Needles, paths: Paths, limits: Limits) -> ServedEntry | RejectedEntry:
    """Download ep (or copy it in, for a dir show) and serve it, cut if it can be.

    Raises DownloadError if the download fails, and OSError if this machine
    can't probe, decode or write (ffmpeg missing, a full disk, the OOM killer):
    both are for the next run, and leave nothing behind.

    It's rejected, and never served, if it's unfetchable (a bad URL, too large)
    or ffprobe finds it isn't an episode's audio: it could be anything (a web
    page, say). Past the probe it's audio, so if decoding, matching or cutting
    fails any other way, it's served uncut: a missed ad beats a missing episode.
    """
    name = episode_filename(ep)
    src = os.path.join(paths.downloads, name)
    dest = os.path.join(paths.served, name)
    stem, ext = os.path.splitext(dest)
    part = f"{stem}.part{ext}"  # ffmpeg picks the format by extension
    try:
        if show.dir is not None:
            local.copy_in(show.dir, ep, src, max_bytes=limits.max_episode_bytes)
        else:
            download(ep.url, src, max_bytes=limits.max_episode_bytes, deadline_s=limits.download_deadline_s)
    except UnfetchableError as err:
        return {"status": "rejected", "episode": record(ep), "error": str(err)}
    try:
        try:
            check_audio(src)
        except NotAudioError as err:
            return {"status": "rejected", "episode": record(ep), "error": str(err)}
        cuts, duration, error = cut_or_copy(src, part, needles, show, limits)
        os.replace(part, dest)
    finally:
        for path in (src, part):
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
    return {
        "status": "served",
        "episode": record(ep),
        "file": name,
        "length": os.path.getsize(dest),
        "duration": duration,
        "cuts": cuts,
        "error": error,
    }


def cut_or_copy(
    src: str, part: str, needles: Needles, show: Show, limits: Limits
) -> tuple[list[tuple[float, float]], float | None, str | None]:
    """Write src's cut to part, or src itself if there are no cuts or decoding
    or cutting fails. Returns (cuts made, duration if known, why it's uncut)."""
    try:
        samples = decode(
            src, max_seconds=limits.max_episode_s, timeout=limits.decode_timeout_s, formats=EPISODE_FORMATS
        )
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


def log_outcome(show_name: str, guid: str, e: Outcome) -> None:
    """Log what cut_episode or download_failed did with an episode."""
    if e["status"] == "rejected":
        log("rejected", show=show_name, guid=guid, error=e["error"])
    elif e["status"] == "failing":
        log("download_failed", show=show_name, guid=guid, since=e["since"], error=e["error"])
    else:
        log("served", show=show_name, guid=guid, cuts=len(e["cuts"]), uncut_because=e["error"])


def read_source(show: Show) -> tuple[bytes, list[Episode]]:
    """The show's upstream feed and its episodes, newest first: fetched, or for a
    dir show, made from the files in its dir."""
    if show.dir is not None:
        eps = local.episodes(show.dir, datetime.datetime.now(datetime.UTC))
        return local.feed_xml(show.name, eps), eps
    if show.feed is None:
        raise ValueError(f"[{show.name}] has neither a feed nor a dir")  # config.show refuses this
    upstream = fetch_feed(show.feed)
    return upstream, parse_feed(upstream)


def read_image(path: str | None) -> bytes | None:
    if path is None:
        return None
    with open(path, "rb") as f:
        return f.read()


def covers(paths: Paths) -> list[str]:
    """The names of the covers under --out/SHOW, oldest first."""
    names = [n for n in os.listdir(paths.served) if n.startswith("cover-") and n.endswith(".jpg")]
    return sorted(names, key=lambda n: os.path.getmtime(os.path.join(paths.served, n)))


def make_cover(show: Show, upstream: bytes, paths: Paths) -> str | None:
    """The name of the show's cover under --out/SHOW, drawn if it's not there
    yet, or None to leave upstream's."""
    if show.feed_image is None and show.feed_overlay is None:
        return None
    try:
        overlay = read_image(show.feed_overlay)
        if show.feed_image is not None:
            art = read_image(show.feed_image)
        elif (url := cover_url(upstream)) is not None:
            os.makedirs(paths.art, exist_ok=True)
            art = cover.upstream_art(url, paths.art)
        else:
            art = None
        name = cover.file_name(art, overlay, show.overlay_backdrop)
        path = os.path.join(paths.served, name)
        if not os.path.exists(path):
            write_atomically(path, cover.render(art, overlay, backdrop=show.overlay_backdrop))
            log("cover_drawn", show=show.name, file=name)
    except Exception as err:  # a cover is never worth holding up the feed
        log("cover_failed", show=show.name, error=error_text(err))
        return covers(paths)[-1] if covers(paths) else None
    return name


def write_feed(show: Show, state: State, upstream: bytes, paths: Paths, base_url: str) -> None:
    """Write --out/SHOW/feed.xml and the cover it names, and delete older covers."""
    cover_name = make_cover(show, upstream, paths)
    relabel = Relabel(
        title=show.feed_title,
        author=show.feed_author,
        cover=served_url(base_url, show.name, cover_name) if cover_name is not None else None,
    )
    feed_xml = rewrite_feed(upstream, served(state, base_url, show.name), relabel)
    write_atomically(os.path.join(paths.served, "feed.xml"), feed_xml)
    for name in covers(paths):  # once the feed no longer names them
        if name != cover_name:
            os.remove(os.path.join(paths.served, name))


def run_show(show: Show, workdir: str, out: str, base_url: str, limits: Limits) -> None:
    paths = Paths(workdir, out, show.name)
    os.makedirs(paths.downloads, exist_ok=True)
    os.makedirs(paths.served, exist_ok=True)
    state = load_state(paths.state)
    try:
        upstream, eps = read_source(show)
    except (OSError, http.client.HTTPException, ValueError, ElementTree.ParseError) as err:
        log("feed_failed", show=show.name, error=error_text(err))
        return

    todo, marks = select(show, state, eps)
    by_guid = {e.guid: e for e in eps}
    for guid, status in marks.items():
        state[guid] = {"status": status, "episode": record(by_guid[guid])}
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
            outcome: Outcome
            try:
                outcome = cut_episode(ep, show, needles, paths, limits)
            except DownloadError as err:
                now = datetime.datetime.now(datetime.UTC)
                outcome = download_failed(state.get(ep.guid), ep, str(err), now)
            state[ep.guid] = outcome
            save_state(paths.state, state)
            log_outcome(show.name, ep.guid, outcome)

    # Keep each served item as upstream lists it now, for when it stops.
    for guid, item in items_by_guid(upstream).items():
        if (e := state.get(guid)) is not None and e["status"] == "served":
            e["item"] = item.decode()

    for guid in to_prune(show, state):
        e = state[guid]
        if e["status"] != "served":
            continue  # to_prune gives only served guids: this is for the type checker
        file = os.path.join(paths.served, e["file"])
        if os.path.exists(file):
            os.remove(file)
        state[guid] = {"status": "pruned", "episode": e["episode"]}
        log("pruned", show=show.name, guid=guid)
    save_state(paths.state, state)

    write_feed(show, state, upstream, paths, base_url)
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
        shows = load_config(find_config(workdir)).shows
        for show in shows.values():
            try:
                load_needles(show)
            except RuntimeError as err:
                return False, f"[{show.name}] cue clips: {err}"
            if show.feed_image is not None or show.feed_overlay is not None:
                try:
                    image, overlay = read_image(show.feed_image), read_image(show.feed_overlay)
                    cover.render(image, overlay, backdrop=show.overlay_backdrop)
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as err:
                    return False, f"[{show.name}] cover: {err}"
            if show.dir is not None and not os.path.isdir(show.dir):
                return False, f"[{show.name}] dir {show.dir} is not a directory"
    except (OSError, ValueError) as err:
        return False, f"config.toml: {err}"
    return True, f"{len(shows)} show(s), cue clips decode, cover images draw, dirs exist"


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
    ap.add_argument("--workdir", required=True, help="where config.toml, the cue clips and private state live")
    ap.add_argument("--out", required=True, help="the served directory: SHOW/feed.xml and SHOW/FILE")
    ap.add_argument("--base-url", required=True, help="the URL --out is served at")
    ap.add_argument("--show", action="append", help="only this show (repeatable)")
    ap.add_argument("--self-test", action="store_true", help="check this machine can run it, then exit")
    ap.add_argument("--debug", action="store_true", help="log each ffmpeg and ffprobe command to stderr")
    args = ap.parse_args(argv)
    if args.debug:
        logging.basicConfig(level=logging.DEBUG, stream=sys.stderr, format="%(name)s: %(message)s")

    workdir = os.path.abspath(args.workdir)
    if args.self_test:
        sys.exit(0 if self_test(workdir, os.path.abspath(args.out)) else 1)
    try:
        cfg = load_config(find_config(workdir))
    except (OSError, ValueError) as err:
        sys.exit(str(err))
    shows = cfg.shows
    unknown = set(args.show or []) - set(shows)
    if unknown:
        sys.exit(f"Not in config.toml: {', '.join(sorted(unknown))}")
    failed = False
    for show in shows.values():
        if not args.show or show.name in args.show:
            try:
                run_show(show, workdir, os.path.abspath(args.out), args.base_url, cfg.limits)
            except Exception as err:  # one show's failure must not stop the others
                log("show_failed", show=show.name, error=error_text(err))
                traceback.print_exc()  # to stderr: where, which the log line has no room for
                failed = True
    if failed:
        sys.exit(1)
