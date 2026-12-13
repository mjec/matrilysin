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

    uv run cue-trial --workdir ~/cue-trial            # everything still to do
    uv run cue-trial --workdir ~/cue-trial --show bb  # one show
    uv run cue-trial --workdir ~/cue-trial --rerun    # match again (new clip,
                                                      # thresh or limit); a verdict is
                                                      # kept if the cuts didn't change

Cue kinds and how breaks are planned: see matrilysin.plan, appended below in --help.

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
from collections.abc import Collection, Iterable
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from matrilysin import plan
from matrilysin.match import DEFAULT_THRESH, RATE, Audio, far_quarter, find_cue
from matrilysin.plan import Cut, cut_points_in_output, fmt_ts, keep_segments, plan_cuts

RESULT_FORMAT = 7
DEFAULT_RESCUE_THRESH = 0.8
DEFAULT_CLEAR_ZONE = 30
DEFAULT_MIN_GAP = 30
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
    ap = argparse.ArgumentParser(description=f"{__doc__}\n{plan.__doc__}",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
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
