"""Find an episode's ad breaks: match each cue clip against its audio, then plan
the cuts. What trial and the fetcher do with each episode, less the files."""

import dataclasses
from collections.abc import Mapping

from matrilysin.audio import decode
from matrilysin.config import Show
from matrilysin.match import RATE, Audio, Match, far_quarter, find_cue
from matrilysin.plan import Cut, plan_cuts


@dataclasses.dataclass(frozen=True)
class Needles:
    """A show's cue clips, decoded once and matched against each episode."""

    clips: Mapping[str, Audio]  # kind -> the whole clip
    # "begin"/"end" -> the far quarters that find that edge of a break
    quarters: dict[str, list[Audio]]


@dataclasses.dataclass(frozen=True)
class Breaks:
    duration: float  # seconds
    matches: dict[str, list[Match]]  # kind -> whole-clip matches
    partials: dict[str, list[Match]]  # "begin"/"end" -> far-quarter matches
    best_miss: dict[str, float]  # kind -> the best whole-clip score below thresh
    cuts: list[Cut]
    notes: list[str]


def needles_from(clips: Mapping[str, Audio]) -> Needles:
    """The clips, and the far quarters of the begin and end clips (and the
    bumper clip) by the edge they find."""
    quarters = {
        k: [far_quarter(k, clips[clip])[0] for clip in (k, "bumper") if clip in clips] for k in ("begin", "end")
    }
    return Needles(clips, quarters)


def load_needles(show: Show) -> Needles:
    return needles_from({k: decode(p) for k, p in show.cues.items()})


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
    return Breaks(
        duration=duration,
        matches=matches,
        partials=partials,
        best_miss={k: miss for k, (_, miss) in found.items()},
        cuts=cuts,
        notes=notes,
    )
