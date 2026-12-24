"""Find audio that plays more than once across a show's episodes, such as ads.

    uv run matrilysin cue --feed URL --dir eps --sample 20  # 1. download some
    uv run matrilysin repeats --dir eps -o repeats          # 2. a clip per repeat

Writes one clip for each repeat into --output, a new or empty directory, and
lists where each plays. A clip is named for the episode and time it was cut
from, and its length: EPISODE@MM-SS-19s.wav.

Listen to every one. Ads repeat, but so do theme music, stings, credits and
promos you may want to keep, and nothing here can tell them apart. Move the ones
that are ads, from start to end, to the directory a show's ads setting names in
config.toml: each is then cut wherever all of it plays.

It compares every pair of episodes, and each with itself, by a rough fingerprint
of its sound, then lines the copies' waveforms up and keeps the longest stretch
they share. The clip stops up to 0.1 s inside what they share, so a cut made
with it may leave a sliver of ad in. A short pause is kept, but a second of
silence ends a clip.

Two ads that always play together come out as one clip, until an episode has
them apart: then there may be a clip of each and one of both. Keep those that are
all ad. The number by each place is the clip's score there, as an ad: "no
match" is a copy that sounds alike but would be left in, as it's a different
version, or runs at a slightly different speed. A clip may play in a place not
listed, as when it's also part of a longer repeat: trial shows every cut.

An ad that plays only once isn't found: more episodes find more. Needs ffmpeg on
PATH.
"""

import argparse
import dataclasses
import functools
import itertools
import os
import shutil
import sys
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.typing as npt

from matrilysin import audio, match
from matrilysin.breaks import AD_THRESH, MIN_AD_S
from matrilysin.cue import FRAME_S, best_correlation, episodes_in, fmt_time, longest_span, ncc_frames, write_wav
from matrilysin.match import RATE, Audio

# The fingerprint is Haitsma and Kalker's ("A Highly Robust Audio Fingerprinting
# System", 2002): 32 bits every HOP samples, each whether the difference in energy
# between two neighbouring bands rose or fell. It ignores level and polarity, and
# survives re-encoding and small changes of speed.
HOP = 100
WINDOW = 3000
BANDS = np.geomspace(300, 2000, 34)  # Hz
FRAMES_PER_S = RATE // HOP
CHUNK_FRAMES = 1000  # fingerprinted at a time: each is WINDOW samples long
# A stretch where two episodes have this many identical 32 bits, at one offset,
# is worth comparing bit by bit.
STRETCH_FRAMES = 5 * FRAMES_PER_S
MIN_HITS = 4
MAX_SAME = 20  # of one 32 bits, how many copies to look at: a steady tone has thousands
MAX_OFFSETS = 1000  # per pair of episodes, the likeliest first
MAX_BIT_ERRORS = 0.33  # over a second; audio that differs has about 0.5
MIN_LOUD = 0.3  # of that second, or it's a pause, and no evidence
SAME_PLACE = 0.7  # two spans that overlap this much, of their union, are one place
# Lining the waveforms up.
MARGIN_S = 1.0  # a fingerprint finds an edge to about half this
LAG_S = 0.25  # how far off a fingerprint's offset may be
PROBE_S = 4.0
MIN_ALIGN = 0.5
MAX_COPIES = 4  # how many copies of a repeat its clip is made from
SAME = 0.8  # what a clip's outermost frames score in every copy
ALIKE = 0.4  # what those between score, as cue.BRIDGE
MAX_PAUSE_S = 1.0
DEFAULT_MIN_LENGTH = 5.0
DEFAULT_MAX_LENGTH = 120.0
CACHED = 16  # episodes kept decoded: about 60 MB for each hour of audio
WORKERS = 4  # threads, each with an episode's audio in memory

Load = Callable[[str], Audio]


@dataclasses.dataclass(frozen=True)
class Fingerprint:
    bits: npt.NDArray[np.uint32]
    loud: npt.NDArray[np.bool_]  # whether each frame is more than a pause


@dataclasses.dataclass(frozen=True)
class Span:
    """A stretch of an episode, in seconds."""

    file: str
    start: float
    end: float


@dataclasses.dataclass(frozen=True)
class Place:
    file: str
    start: float
    score: float | None  # the clip's, as an ad; None if it would not be cut


@dataclasses.dataclass(frozen=True, eq=False)
class Repeat:
    clip: Audio
    source: Span  # where the clip is from
    places: list[Place]


@dataclasses.dataclass(frozen=True)
class Found:
    repeats: list[Repeat]
    too_long: list[Span]  # one place of each repeat over the longest asked for
    unaligned: list[Span]  # and of each that sounds alike, but whose waveforms differ


def fingerprint(samples: Audio) -> Fingerprint:
    if samples.size < WINDOW + HOP:
        return Fingerprint(np.zeros(0, np.uint32), np.zeros(0, np.bool_))
    windows = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
    taper = np.hanning(WINDOW).astype(np.float32)
    edges = np.searchsorted(np.fft.rfftfreq(WINDOW, 1 / RATE), BANDS)
    parts: list[npt.NDArray[np.float64]] = []
    for i in range(0, windows.shape[0], CHUNK_FRAMES):
        power = np.abs(np.fft.rfft(windows[i : i + CHUNK_FRAMES] * taper, axis=1)) ** 2
        parts.append(np.add.reduceat(power[:, : edges[-1]], edges[:-1], axis=1))
    energy = np.concatenate(parts)
    slope = energy[:, :-1] - energy[:, 1:]
    rose = slope[1:, :32] > slope[:-1, :32]
    bits = (rose * (np.uint32(1) << np.arange(32, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
    total = energy.sum(axis=1)[1:]
    return Fingerprint(bits, total > match.QUIET * total.mean())


def runs(ok: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """[first, end) of each run of True in ok."""
    edges = np.diff(np.concatenate(([0], ok.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist(), strict=True))


def likely_offsets(a: Fingerprint, b: Fingerprint, least: int | None) -> list[int]:
    """How far b's copy of something may be from a's, in frames, the likeliest
    first: where they have MIN_HITS identical bits in a stretch. least is the
    smallest offset to look at, or None for any."""
    in_a, in_b = np.flatnonzero(a.loud), np.flatnonzero(b.loud)
    in_b = in_b[np.argsort(b.bits[in_b], kind="stable")]
    lo = np.searchsorted(b.bits[in_b], a.bits[in_a], "left")
    count = np.minimum(np.searchsorted(b.bits[in_b], a.bits[in_a], "right") - lo, MAX_SAME)
    at_a = np.repeat(in_a, count)
    nth = np.arange(int(count.sum()), dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
    offset = in_b[np.repeat(lo, count) + nth] - at_a
    if least is not None:
        at_a, offset = at_a[offset >= least], offset[offset >= least]
    stretches = a.bits.size // STRETCH_FRAMES + 1
    keys, hits = np.unique((offset + a.bits.size) * stretches + at_a // STRETCH_FRAMES, return_counts=True)
    order = np.argsort(-hits, kind="stable")
    likely = keys[order][hits[order] >= MIN_HITS] // stretches - a.bits.size
    return list(dict.fromkeys(likely.tolist()))[:MAX_OFFSETS]


def alike_at(a: Fingerprint, b: Fingerprint, offset: int) -> list[tuple[int, int]]:
    """The runs of a's frames that sound like b's, offset frames later. A pause of
    under a second doesn't end one."""
    lo, hi = max(0, -offset), min(a.bits.size, b.bits.size - offset)
    if hi - lo < FRAMES_PER_S:
        return []
    loud = a.loud[lo:hi] & b.loud[lo + offset : hi + offset]
    errors = np.bitwise_count(a.bits[lo:hi] ^ b.bits[lo + offset : hi + offset]) * loud
    pad = FRAMES_PER_S // 2

    def over_a_second(x: npt.NDArray[np.integer]) -> npt.NDArray[np.int64]:
        c = np.concatenate(([0], np.cumsum(np.pad(x, (pad, pad)), dtype=np.int64)))
        return (c[2 * pad :] - c[: -2 * pad])[: x.size]

    n_loud = over_a_second(loud.astype(np.int64))
    ok = (over_a_second(errors) < MAX_BIT_ERRORS * 32 * n_loud) & (n_loud >= MIN_LOUD * FRAMES_PER_S)
    return [(lo + s, lo + e) for s, e in runs(ok)]


def shared(a: Fingerprint, b: Fingerprint, min_s: float, same_file: bool) -> list[tuple[float, float, float]]:
    """(start in a, start in b, length), in seconds, of each stretch of min_s or
    more that a and b share."""
    out: list[tuple[float, float, float]] = []
    seen: list[tuple[int, int, int]] = []  # offset, first, end
    least = round(min_s * FRAMES_PER_S)
    for offset in likely_offsets(a, b, least if same_file else None):
        for first, end in alike_at(a, b, offset):
            if end - first < least or any(
                abs(offset - o) < FRAMES_PER_S and min(end, e) - max(first, f) > 0 for o, f, e in seen
            ):
                continue
            seen.append((offset, first, end))
            # A frame's time is the middle of its window.
            t = (first * HOP + WINDOW / 2) / RATE
            out.append((t, t + offset / FRAMES_PER_S, (end - first) / FRAMES_PER_S))
    return out


def grouped(pairs: Iterable[tuple[Span, Span]]) -> list[list[Span]]:
    """The places each repeat plays, from pairs of places that sound alike."""
    by_file: dict[str, list[Span]] = {}
    parent: dict[Span, Span] = {}

    def place(x: Span) -> Span:
        """x, or the span already seen in the same place."""
        for y in by_file.setdefault(x.file, []):
            if min(x.end, y.end) - max(x.start, y.start) >= SAME_PLACE * (max(x.end, y.end) - min(x.start, y.start)):
                return y
        by_file[x.file].append(x)
        parent[x] = x
        return x

    def root(x: Span) -> Span:
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b in pairs:
        parent[root(place(a))] = root(place(b))
    groups: dict[Span, list[Span]] = {}
    for x in parent:
        groups.setdefault(root(x), []).append(x)
    return [sorted(g, key=lambda x: (x.file, x.start)) for g in groups.values()]


def agreement(a: Audio, b: Audio, polarity: int) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """For each FRAME_S from each sample of a and b, the same length: whether they
    are the same there, and whether they are at least alike, or both in a pause
    that isn't too long."""
    frame = round(FRAME_S * RATE)
    score = polarity * ncc_frames(a, b, frame)

    def quiet(x: Audio) -> npt.NDArray[np.bool_]:
        c = np.concatenate(([0.0], np.cumsum(np.asarray(x, dtype=np.float64) ** 2)))
        return (c[frame:] - c[:-frame]) <= match.QUIET * frame * c[-1] / x.size

    pause = quiet(a) & quiet(b)
    for first, end in runs(pause):
        if end - first > MAX_PAUSE_S * RATE:
            pause[first:end] = False
    return score >= SAME, (score >= ALIKE) | pause


def shared_clip(load: Load, copies: Sequence[Span]) -> tuple[Audio, Span] | None:
    """The longest stretch the copies share, and where it is from: whichever copy
    lines up with the most others, then gives the longest. None if no two do."""
    best: tuple[Audio, Span] | None = None
    best_rank = (0, 0)
    for ref in copies:
        whole = load(ref.file)
        lo = max(0, round((ref.start - MARGIN_S) * RATE))
        hi = min(whole.size, round((ref.end + MARGIN_S) * RATE))
        probe_n = min(round(PROBE_S * RATE), round((ref.end - ref.start) * RATE / 2))
        probe_at = round((ref.start + ref.end) / 2 * RATE) - probe_n // 2
        same = alike = np.ones(max(0, hi - lo - round(FRAME_S * RATE) + 1), dtype=np.bool_)
        partners = 0
        for other in copies:
            if other == ref:
                continue
            hay = load(other.file)
            near = max(0, probe_at + round((other.start - ref.start - LAG_S) * RATE))
            k, score = best_correlation(
                hay[near : near + probe_n + round(2 * LAG_S * RATE)], whole[probe_at : probe_at + probe_n]
            )
            if abs(score) < MIN_ALIGN:
                continue
            offset = near + k - probe_at
            window = np.zeros(hi - lo)  # silence where the other episode has nothing
            a, b = max(lo, -offset), min(hi, hay.size - offset)
            window[a - lo : b - lo] = hay[a + offset : b + offset]
            pair_same, pair_alike = agreement(whole[lo:hi], window, -1 if score < 0 else 1)
            same, alike = same & pair_same, alike & pair_alike
            partners += 1
        if not partners:
            continue
        first, end = longest_span(same, alike | same)
        # As in cue: the edge is somewhere in the outermost frame, so stop inside it.
        start, stop = lo + first + round(FRAME_S * RATE), lo + end - 1
        if stop > start and (partners, stop - start) > best_rank:
            best_rank = (partners, stop - start)
            best = (whole[start:stop].copy(), Span(ref.file, start / RATE, stop / RATE))
    return best


def spread(copies: Sequence[Span], n: int) -> list[Span]:
    """n of copies, from as many episodes as can be."""
    nth: dict[str, int] = {}
    turn: list[tuple[int, int]] = []
    for i, x in enumerate(copies):
        nth[x.file] = nth.get(x.file, -1) + 1
        turn.append((nth[x.file], i))
    return [copies[i] for _, i in sorted(turn)[:n]]


def place_of(load: Load, clip: Audio, x: Span) -> Place:
    """Where clip plays around x, as an ad would be found."""
    hay = load(x.file)
    lo = max(0, round((x.start - MARGIN_S) * RATE))
    hi = round((x.end + MARGIN_S) * RATE) + clip.size
    matches, _ = match.find_whole(hay[lo:hi], clip, RATE, AD_THRESH)
    m = max(matches, key=lambda m: m.score, default=None)
    return Place(x.file, lo / RATE + m.start, m.score) if m else Place(x.file, x.start, None)


def clip_versions(load: Load, group: Sequence[Span], min_length_s: float) -> tuple[list[Repeat], list[Span]]:
    """A clip for each version of a sound in group: one from the copies that
    line up, then one from those it doesn't match, until no two do. Returns the
    repeats, and the places whose copies don't line up with any other. Those are
    in the first repeat too, as no match."""
    out: list[Repeat] = []
    left = list(group)
    while len(left) > 1:
        # Any of them may be the odd one out, so look past the first few.
        batches = [spread(left, MAX_COPIES), *itertools.batched(left, MAX_COPIES)]
        made = next((m for b in batches if (m := shared_clip(load, b))), None)
        if made is None:
            break
        clip, source = made
        if clip.size < min_length_s * RATE:
            return out, []
        places = [place_of(load, clip, x) for x in left]
        missed = [x for x, p in zip(left, places, strict=True) if p.score is None]
        if len(left) - len(missed) < 2:  # noqa: PLR2004 -- it takes two places to repeat
            break
        out.append(Repeat(clip, source, [p for p in places if p.score is not None]))
        left = missed
    if out:
        out[0].places.extend(Place(x.file, x.start, None) for x in left)
        out[0].places.sort(key=lambda p: (p.file, p.start))
    return out, left


def find_repeats(files: Sequence[str], load: Load, min_length_s: float, max_length_s: float) -> Found:
    """What plays more than once in files, most places first. load decodes one;
    each is loaded many times, so load should cache."""
    with ThreadPoolExecutor(WORKERS) as pool:

        def fingerprint_of(file: str) -> Fingerprint:
            return fingerprint(load(file))

        prints = dict(zip(files, pool.map(fingerprint_of, files), strict=True))

        def pairs(ab: tuple[str, str]) -> list[tuple[Span, Span]]:
            a, b = ab
            # The fingerprint may lose half a second at each edge.
            found = shared(prints[a], prints[b], max(1.0, min_length_s - 1), same_file=a == b)
            return [(Span(a, s, s + n), Span(b, t, t + n)) for s, t, n in found]

        alike = [p for ps in pool.map(pairs, itertools.combinations_with_replacement(files, 2)) for p in ps]

    out: list[Repeat] = []
    too_long: list[Span] = []
    unaligned: list[Span] = []
    for group in grouped(alike):
        if min(x.end - x.start for x in group) > max_length_s:
            too_long.append(group[0])
            continue
        made, left = clip_versions(load, group, min_length_s)
        out += made
        if not made and left:
            unaligned.append(left[0])
    return Found(sorted(out, key=lambda r: (-len(r.places), -r.clip.size)), too_long, unaligned)


def clip_name(source: Span) -> str:
    """EPISODE@MM-SS-19s.wav: clips from different runs can share a directory, and
    so can two that start together, as an ad alone and with the one after it."""
    minutes, seconds = divmod(int(source.start), 60)
    episode = os.path.splitext(os.path.basename(source.file))[0]
    return f"{episode}@{minutes:02}-{seconds:02}-{source.end - source.start:.0f}s.wav"


def fmt_place(x: Span) -> str:
    return f"{os.path.basename(x.file)} {fmt_time(x.start)}, {x.end - x.start:.0f} s"


def print_repeat(name: str, r: Repeat) -> None:
    episodes = len({p.file for p in r.places})
    print(
        f"{name}: {r.clip.size / RATE:.1f} s, {len(r.places)} places in "
        f"{episodes} episode{'' if episodes == 1 else 's'}"
    )
    for file, ps in itertools.groupby(r.places, key=lambda p: p.file):
        times = ", ".join(f"{fmt_time(p.start)} {'no match' if p.score is None else f'{p.score:.2f}'}" for p in ps)
        print(f"  {os.path.basename(file)}: {times}")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="matrilysin repeats", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dir", required=True, help="a directory of episodes to look in")
    ap.add_argument(
        "-o", "--output", default="repeats", help="the directory to write clips to, new or empty (default: %(default)s)"
    )
    ap.add_argument(
        "--min-length",
        type=float,
        default=DEFAULT_MIN_LENGTH,
        help=f"the shortest clip to write, in seconds, {MIN_AD_S:g} or more (default: %(default)s)",
    )
    ap.add_argument(
        "--max-length",
        type=float,
        default=DEFAULT_MAX_LENGTH,
        help="ignore a repeat longer than this, in seconds, such as a rerun (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    if args.min_length < MIN_AD_S:
        ap.error(f"--min-length must be {MIN_AD_S:g} or more: a shorter clip can't be an ad")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    files = episodes_in(args.dir)
    if not files:
        sys.exit(f"matrilysin repeats: no episodes in {args.dir}")
    if os.path.exists(args.output) and (not os.path.isdir(args.output) or os.listdir(args.output)):
        sys.exit(f"matrilysin repeats: {args.output} is not empty: give -o a new directory")
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: decoding needs it.")

    @functools.lru_cache(maxsize=CACHED)
    def load(file: str) -> Audio:
        # Confined as fetch's are: they may be anyone's files.
        return audio.decode(file, formats=audio.EPISODE_FORMATS)

    print(f"looking for repeats in {len(files)} episodes", flush=True)
    try:
        found = find_repeats(files, load, args.min_length, args.max_length)
    except RuntimeError as err:
        sys.exit(f"matrilysin repeats: {err}")
    os.makedirs(args.output, exist_ok=True)
    for r in found.repeats:
        name = clip_name(r.source)
        write_wav(os.path.join(args.output, name), r.clip)
        print_repeat(name, r)
    print(f"wrote {len(found.repeats)} clips to {args.output}. Listen to each: a repeat may be show, not an ad")
    for x in found.too_long:
        print(f"note: left out a repeat over {args.max_length:g} s (--max-length), at {fmt_place(x)}")
    for x in found.unaligned:
        print(f"note: left out a repeat whose copies don't line up, as at different speeds, at {fmt_place(x)}")


if __name__ == "__main__":
    main()
