"""Find an episode's ad breaks: match each cue clip and ad clip against its
audio, then plan the cuts. What trial and the fetcher do with each episode, less
the files."""

import dataclasses
import os
from collections.abc import Mapping

from matrilysin.audio import decode
from matrilysin.config import Show
from matrilysin.feed import AUDIO_EXTENSIONS
from matrilysin.match import RATE, Audio, Match, far_quarter, find_cue, find_whole
from matrilysin.plan import Cut, fmt_ts, plan_cuts, with_ads

AD_EXTENSIONS = AUDIO_EXTENSIONS | {".wav", ".flac"}
# What an ad must score. Not a show's thresh, which may be low for a cue that
# varies: a match cuts all of the ad, with no second cue to confirm it.
AD_THRESH = 0.8
# Shorter is likelier a sting saved as an ad by mistake, which would be cut from
# the show wherever it plays.
MIN_AD_S = 3.0


@dataclasses.dataclass(frozen=True)
class Needles:
    """A show's cue and ad clips, decoded once and matched against each episode."""

    clips: Mapping[str, Audio]  # kind -> the whole clip
    # "begin"/"end" -> the far quarters that find that edge of a break
    quarters: dict[str, list[Audio]]
    ads: Mapping[str, Audio] = dataclasses.field(default_factory=dict[str, Audio])  # file name -> the whole ad


@dataclasses.dataclass(frozen=True)
class Breaks:
    duration: float  # seconds
    matches: dict[str, list[Match]]  # kind -> whole-clip matches; "ad" is every ad clip's
    partials: dict[str, list[Match]]  # "begin"/"end" -> far-quarter matches
    best_miss: dict[str, float]  # kind -> the best whole-clip score below thresh
    cuts: list[Cut]
    notes: list[str]


def needles_from(clips: Mapping[str, Audio], ads: Mapping[str, Audio] | None = None) -> Needles:
    """The clips, the far quarters of the begin and end clips (and the bumper
    clip) by the edge they find, and the ads."""
    quarters = {
        k: [far_quarter(k, clips[clip])[0] for clip in (k, "bumper") if clip in clips] for k in ("begin", "end")
    }
    return Needles(clips, quarters, ads or {})


def ad_files(directory: str) -> list[str]:
    """The ad clips in directory, by name: its audio files, but not hidden ones
    or those in subdirectories. Empty if there's no such directory."""
    if not os.path.isdir(directory):
        return []
    return [
        path
        for name in sorted(os.listdir(directory))
        if not name.startswith(".")
        and os.path.splitext(name)[1].lower() in AD_EXTENSIONS
        and os.path.isfile(path := os.path.join(directory, name))
    ]


def load_ads(directory: str) -> dict[str, Audio]:
    """The ads in directory, by file name. Raises RuntimeError, as decode does,
    if there are none (fetch cuts an episode once, so it would serve them all
    with their ads in), or one is under MIN_AD_S."""
    ads: dict[str, Audio] = {os.path.basename(p): decode(p) for p in ad_files(directory)}
    if not ads:
        raise RuntimeError(f"no ad clips in {directory}")
    for name, clip in ads.items():
        if clip.size < MIN_AD_S * RATE:
            raise RuntimeError(
                f"ad clip {os.path.join(directory, name)} is {clip.size / RATE:.1f} s: "
                f"an ad is cut wherever it plays, so it must be at least {MIN_AD_S:g} s"
            )
    return ads


def load_needles(show: Show) -> Needles:
    clips = {k: decode(p) for k, p in show.cues.items()}
    return needles_from(clips, load_ads(show.ads) if show.ads is not None else None)


def find_breaks(hay: Audio, needles: Needles, show: Show, rate: int = RATE) -> Breaks:
    """Match needles against hay, an episode's samples at rate, and plan its
    cuts with show's settings."""
    found = {k: find_cue(hay, n, rate, show.thresh) for k, n in needles.clips.items()}
    matches = {k: ms for k, (ms, _) in found.items()}
    partials = {
        k: sorted((x for q in qs for x in find_cue(hay, q, rate, show.rescue_thresh)[0]), key=lambda x: x.start)
        for k, qs in needles.quarters.items()
        if qs
    }
    duration = hay.size / rate
    cuts, notes = plan_cuts(
        matches,
        partials,
        duration,
        show.max_head,
        show.max_break,
        show.max_tail,
        show.thresh,
        show.rescue_thresh,
        show.clear_zone,
        show.min_gap,
        merge_gap=show.merge_gap,
    )
    best_miss = {k: miss for k, (_, miss) in found.items()}
    if needles.ads:
        by_ad = {name: find_whole(hay, ad, rate, AD_THRESH) for name, ad in needles.ads.items()}
        named = sorted(((x, name) for name, (ms, _) in by_ad.items() for x in ms), key=lambda p: p[0].start)
        matches["ad"] = [x for x, _ in named]
        best_miss["ad"] = max(miss for _, miss in by_ad.values())
        cuts = with_ads(cuts, matches["ad"])
        notes += [f"ad at {fmt_ts(x.start)} is {name}" for x, name in named]
    return Breaks(
        duration=duration,
        matches=matches,
        partials=partials,
        best_miss=best_miss,
        cuts=cuts,
        notes=notes,
    )
