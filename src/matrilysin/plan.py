"""Plan cuts from cue matches.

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

Mid-roll matches within merge_gap seconds (5 by default) of each other are one
bumper; merge_gap is under min_gap, so this never merges matches that would
otherwise be dropped as crowded. One that matched the bumper clip can open or
close a break. Otherwise it either opens one or closes one: if
it matched both the begin and end clips, the stronger match decides, and a note
says so. Walking through the bumpers in order, one opens a break and the next
that can close it does, if the break comes out no longer than max_break. A break
still open at the end, opened within max_tail seconds of the end of the file,
runs to the end. Bumpers less than min_gap seconds from another are dropped:
real ones are separated by ad breaks or show segments, both longer than that.
Anything that does not fit (a begin with no end, a break longer than max_break,
a tail further than max_tail from the end) is left in and noted: a missed ad
beats cut content.

Ads are apart from all this. An ad clip is a whole ad, not a cue beside one, so
wherever all of it matches, the ad is cut, from its start to its end: no limit,
gap or clear zone applies, as nothing but the clip itself goes. One that overlaps
or touches another cut makes one cut with it. Audio between two ads stays in.

The host often talks over the show-side edge of a bumper (the start of a begin
cue, the end of an end cue), which drags the whole clip's score down. So the
show-distant quarter of each begin and end clip (both quarters of a bumper clip)
is matched too, and a quarter scoring rescue_thresh or more completes a break
whose other cue is strong. Such a cut starts (or ends) at the clean quarter, so
voiced-over words stay in.
"""

import dataclasses
from collections.abc import Iterable, Mapping

from matrilysin.match import Match

MERGE_GAP = 5  # seconds: mid-roll matches closer than this are the same bumper


@dataclasses.dataclass(frozen=True)
class Cut:
    start: float
    end: float
    kind: str  # head, break, tail, ad

    @property
    def length(self) -> float:
        return self.end - self.start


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
            for k in ("begin", "end", "bumper")
        )
        if best_bumper:
            found.append(Bumper(start, end, best_begin or best_bumper, best_end or best_bumper))
            continue
        role = "begin" if best_end is None or (best_begin and best_begin.score >= best_end.score) else "end"
        if best_begin and best_end:
            notes.append(
                f"bumper at {fmt_ts(start)} matched begin {best_begin.score:.2f} and end "
                f"{best_end.score:.2f}; taken as {role}"
            )
        found.append(Bumper(start, end, best_begin if role == "begin" else None, best_end if role == "end" else None))
    return found


def plan_cuts(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917 -- see the docstring; splitting it hides the order
    matches: Mapping[str, list[Match]],
    partials: Mapping[str, list[Match]],
    duration: float,
    max_head: float | None,
    max_break: float | None,
    max_tail: float | None,
    thresh: float,
    rescue_thresh: float,
    clear_zone: float,
    min_gap: float,
    merge_gap: float = MERGE_GAP,
) -> tuple[list[Cut], list[str]]:
    """Turn cue matches into cuts.

    matches: {kind: [Match]} of whole clips, for the configured kinds. Only
    those scoring thresh or more count.
    partials: {"begin"/"end": [Match]} of the show-distant quarters
    (far_quarter; a bumper clip's last quarter counts as "begin" and its first
    as "end"). One scoring rescue_thresh or more completes a break whose other
    cue is a strong whole-clip match: within max_break of it, at least min_gap
    long, not reaching past the neighbouring bumper, strongest first. A partial
    alone never cuts.

    The head and tail are decided first. Begin and end matches (and quarters) in
    the head cut or within clear_zone seconds after it (or after the file's
    start, if there is no head cut), or within clear_zone seconds before the
    tail cut or in it (or before the file's end), are ignored: some shows' intro
    and outro bumpers hold the same sting as their breaks.

    The rest are grouped into bumpers, merge_gap apart at most (see bumpers()),
    which must be less than min_gap. Bumpers less than min_gap
    seconds from another are dropped. Then, in order: outside a break, a bumper
    that can begin one does; inside, the next bumper that can end it does, if
    the break is no longer than max_break. A begin inside a break replaces the
    open one; a break that would run too long is left in, and a bumper clip's
    bumper starts the next one. That resyncs after a missed bumper. A bumper
    left without a partner may still be rescued: a begin by an end quarter after
    it, an end by a begin quarter before it, and a bumper clip's bumper by
    either, in that order. The last bumper still open, if it can begin a break
    and there is no tail cut, runs to the end of the file when that is no more
    than max_tail seconds (tried after an end quarter, before a begin one).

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
            notes.append(
                f"tail at {fmt_ts(t.start)} ignored: {duration - t.start:.0f} s from the end, "
                f"longer than max_tail {max_tail} s"
            )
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

    found = bumpers(strong, notes, merge_gap)
    crowded = {
        i
        for i in range(len(found))
        for j in (i - 1, i + 1)
        if 0 <= j < len(found) and max(found[i].start, found[j].start) - min(found[i].end, found[j].end) < min_gap
    }
    if crowded:
        notes.append(f"dropped {len(crowded)} {what} event(s) less than {min_gap:g} s from another")
    events = [b for i, b in enumerate(found) if i not in crowded]

    # The bumper that opened the current break: its index into events, and its
    # begin match.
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
            notes.append(
                f"{opener.role} at {fmt_ts(opener.start)} to {b.role} at {fmt_ts(b.start)} is "
                f"{length:.0f} s, longer than max_break {max_break} s; left in"
            )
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
        cands = [r for r in rescuers.get("end", []) if r.start >= x.end and r.end <= hi and r.end - x.start >= min_gap]
        if not cands:
            return False
        r = max(cands, key=lambda c: c.score)
        cuts.append(Cut(x.start, r.end, "break"))
        notes.append(
            f"end rescued at {fmt_ts(r.start)} (first quarter {r.score:.2f}) "
            f"for {events[i].role} at {fmt_ts(events[i].start)}"
        )
        return True

    def rescue_begin(i: int, x: Match) -> bool:
        if max_break is None:
            return False
        lo = max(x.end - max_break, events[i - 1].end if i > 0 else 0.0)
        cands = [
            r for r in rescuers.get("begin", []) if r.start >= lo and r.end <= x.start and x.end - r.start >= min_gap
        ]
        if not cands:
            return False
        r = max(cands, key=lambda c: c.score)
        cuts.append(Cut(r.start, x.end, "break"))
        notes.append(
            f"begin rescued at {fmt_ts(r.start)} (last quarter {r.score:.2f}) "
            f"for {events[i].role} at {fmt_ts(events[i].start)}"
        )
        return True

    def run_to_end(i: int, x: Match) -> bool:
        if i != last_open or tail_start is not None or not within(duration - x.start, max_tail):
            return False
        cuts.append(Cut(x.start, duration, "tail"))
        notes.append(
            f"{unpaired(events[i])}; cut to the end of the file, {duration - x.start:.0f} s, "
            f"within max_tail {max_tail} s"
        )
        return True

    def unpaired(b: Bumper) -> str:
        at = fmt_ts(b.start)
        return {
            "begin": f"begin at {at} has no end",
            "end": f"end at {at} has no begin",
            "bumper": f"bumper at {at} has no partner",
        }[b.role]

    for i in sorted(set(lonely)):
        b = events[i]
        if (b.begin and (rescue_end(i, b.begin) or run_to_end(i, b.begin))) or (
            b.end_match and rescue_begin(i, b.end_match)
        ):
            continue
        notes.append(unpaired(b) + ("; ignored" if b.role == "end" else "; left in"))

    return sorted(cuts, key=lambda c: c.start), notes


def with_ads(cuts: Iterable[Cut], ads: Iterable[Match]) -> list[Cut]:
    """plan_cuts' cuts and one for each ad, in time order. Those that overlap or
    touch are one cut, which is an "ad" only if nothing else is in it."""
    out: list[Cut] = []
    for c in sorted([*cuts, *(Cut(x.start, x.end, "ad") for x in ads)], key=lambda c: c.start):
        if out and c.start <= out[-1].end:
            last = out[-1]
            out[-1] = Cut(last.start, max(last.end, c.end), c.kind if last.kind == "ad" else last.kind)
        else:
            out.append(c)
    return out


def within(value: float, limit: float | None) -> bool:
    """Whether value is at most limit. Never with no limit: that cut is not
    configured."""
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
    """Where each cut joins in the cut file: its start less everything removed
    before it."""
    removed = 0.0
    out: list[float] = []
    for c in cuts:
        out.append(c.start - removed)
        removed += c.length
    return out


def fmt_ts(seconds: float) -> str:
    s = round(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"
