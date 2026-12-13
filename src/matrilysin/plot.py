"""Plot cue match score against time for one episode, as self-contained HTML or SVG.

For comparing cue clips by eye: a short clip against a long one, or a clip against
its own quarters (--quarters adds the first and last quarter of each cue).

    uv run matrilysin plot episode.mp3 cues/begin.wav cues/end.wav --quarters -o out.html

Each series is the normalised cross-correlation score (see match.similarity)
at every lag, reduced to the maximum per bucket so a narrow peak is never lost to
downsampling.

The HTML (the default) is one self-contained interactive page, its script inlined
from plot.js, with scores at 0.05 s resolution:

  - drag across the chart to zoom to that range; the wheel zooms around the
    cursor and shift+wheel pans; double-click or 0 resets; Backspace goes back
  - the overview strip shows the whole episode: drag its window to pan, drag
    the window's edges to resize it, click elsewhere to jump there
  - drag the red threshold line to move it: peaks and the peak list follow
  - click a peak in the list to zoom to it; hover the chart for every series'
    score at that moment; alt-click a series to show only that one
  - the view and threshold are kept in the URL, so a reload keeps your place

-o something.svg writes a static SVG instead, at 1 s resolution. Open either in
any browser. Needs ffmpeg on PATH.
"""

import argparse
import base64
import html
import json
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import signal

from matrilysin import audio, match, plan

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7A7A00", "#444444")
TICK_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
MAX_TICKS = 24
# Label at most one peak per series in this many seconds: a rhythmic bumper also
# scores well a beat either side of its real position, which would bury the label.
LABEL_SPACING_S = 10
# Scores of any float type: match's float32, or a test's float64.
Floats = npt.NDArray[np.floating[Any]]


@dataclass(frozen=True)
class Series:
    label: str
    ys: list[float]  # score per bucket
    peaks: list[tuple[float, float]]  # [(seconds, score)] of peaks at or above the threshold
    spacing_s: float = LABEL_SPACING_S  # the page keeps one peak per this many seconds


# ---------------------------------------------------------------- pure logic


def bucket_max(score: Floats, size: int) -> Floats:
    """The maximum of each run of size samples; the last run may be short."""
    if score.size == 0:
        return score
    return np.maximum.reduceat(score, np.arange(0, score.size, size))


def peaks_above(score: Floats, rate: int, thresh: float, distance: int) -> list[tuple[float, float]]:
    """[(seconds, score)] of local maxima scoring thresh or more, at least distance
    samples apart (a cue's length, so its own shoulders are not separate peaks)."""
    idx, _ = signal.find_peaks(score, distance=distance)
    return [(float(k) / rate, float(score[k])) for k in idx if score[k] >= thresh]


def ticks(duration: float) -> list[int]:
    """Tick times in seconds from 0: the smallest round step giving few enough ticks
    (every 5 minutes for a typical episode)."""
    step = next((s for s in TICK_STEPS if duration / s <= MAX_TICKS), TICK_STEPS[-1])
    return list(range(0, int(duration) + 1, step))


def build_svg(  # noqa: PLR0913, PLR0917
    series: Sequence[Series], bucket_s: float, thresh: float, width: int = 1600, height: int = 520, legend: bool = True
) -> str:
    """SVG text for the series; x is seconds from the start, y is score 0 to 1.

    Each series' line and peak labels are one group, id series-<i>, so a page can
    show or hide it.
    """
    left, right, top, bottom = 56, 16, 16, 40
    legend_row = 18
    legend_h = legend_row * len(series) + 8 if legend else 0
    total_h = height + legend_h
    pw, ph = width - left - right, height - top - bottom
    duration = max((len(s.ys) for s in series), default=1) * bucket_s

    def x(seconds: float) -> float:
        return left + pw * seconds / duration

    def y(score: float) -> float:
        return top + ph * (1 - score)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_h}" '
        f'viewBox="0 0 {width} {total_h}" font-family="sans-serif" font-size="12">',
        f'<rect width="{width}" height="{total_h}" fill="white"/>',
    ]
    for i in range(6):
        v = i / 5
        out.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{left + pw}" y2="{y(v):.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for t in ticks(duration):
        out.append(f'<line x1="{x(t):.1f}" y1="{top}" x2="{x(t):.1f}" y2="{top + ph}" stroke="#eee"/>')
        out.append(f'<text x="{x(t):.1f}" y="{top + ph + 16}" text-anchor="middle">{plan.fmt_ts(t)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
    out.append(
        f'<line x1="{left}" y1="{y(thresh):.1f}" x2="{left + pw}" y2="{y(thresh):.1f}" '
        f'stroke="#c00" stroke-dasharray="6 4"/>'
    )
    out.append(
        f'<text x="{left + pw - 4}" y="{y(thresh) - 4:.1f}" text-anchor="end" fill="#c00">thresh {thresh:g}</text>'
    )
    for i, s in enumerate(series):
        colour = PALETTE[i % len(PALETTE)]
        points = " ".join(f"{x(j * bucket_s):.1f},{y(v):.1f}" for j, v in enumerate(s.ys))
        out.append(f'<g id="series-{i}">')
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="1.2"/>')
        for seconds, score in s.peaks:
            out.append(
                f'<text x="{x(seconds):.1f}" y="{y(score) - 4:.1f}" text-anchor="middle" '
                f'fill="{colour}">{plan.fmt_ts(seconds)} {score:.2f}</text>'
            )
        out.append("</g>")
        if not legend:
            continue
        ly = height + 8 + legend_row * i + 10
        out.append(
            f'<line x1="{left}" y1="{ly - 4}" x2="{left + 28}" y2="{ly - 4}" stroke="{colour}" stroke-width="3"/>'
        )
        out.append(f'<text x="{left + 36}" y="{ly}">{html.escape(s.label, quote=False)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def encode_scores(ys: Sequence[float]) -> str:
    """Scores as base64 bytes, 0..1 in steps of 1/255: compact enough to inline
    an hour of 0.05 s buckets (about 100 KB a series) and finer than the eye."""
    q = np.rint(np.clip(np.asarray(ys, dtype=np.float64), 0.0, 1.0) * 255).astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode("ascii")


def default_bucket(fmt: str) -> float:
    """Seconds per point: fine for the zoomable page, coarse for a static SVG."""
    return 0.05 if fmt == "html" else 1.0


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>@TITLE@: cue scores</title>
<style>
  body { font-family: sans-serif; margin: 1em; color: #222; }
  h1 { font-size: 1.1em; font-weight: normal; margin: 0 0 0.3em; }
  .help { color: #666; font-size: 0.85em; margin: 0 0 0.6em; }
  .bar { display: flex; flex-wrap: wrap; gap: 0.4em 1em; align-items: center; margin-bottom: 0.5em; }
  #toggles label { display: inline-flex; align-items: center; gap: 0.35em; cursor: pointer; }
  .swatch { display: inline-block; width: 1.6em; height: 0.3em; flex: none; }
  #viewinfo { font-variant-numeric: tabular-nums; color: #444; }
  .layout { display: flex; gap: 1em; align-items: flex-start; }
  .charts { flex: 1; min-width: 0; }
  .charts canvas { display: block; touch-action: none; user-select: none; }
  #overview { margin-top: 6px; }
  #peaks { width: 18em; flex: none; max-height: 640px; overflow-y: auto; font-size: 0.85em; }
  #peaks section { margin-bottom: 0.8em; }
  #peaks section.hidden { opacity: 0.4; }
  .peak-head { display: flex; align-items: center; gap: 0.4em; font-weight: bold; }
  .peak-stats { color: #666; margin: 0.15em 0 0.3em; }
  .peak-list { display: flex; flex-wrap: wrap; gap: 0.25em; }
  .peak-list button { font: inherit; font-variant-numeric: tabular-nums; padding: 0.1em 0.4em; cursor: pointer; }
  #tooltip { position: absolute; pointer-events: none; background: rgba(255, 255, 255, 0.95);
             border: 1px solid #bbb; border-radius: 4px; padding: 0.3em 0.5em; font-size: 0.8em;
             box-shadow: 0 1px 4px rgba(0, 0, 0, 0.15); }
  .tip-time { font-weight: bold; margin-bottom: 0.2em; }
  .tip-row { display: flex; align-items: center; gap: 0.4em; }
  .tip-row b { margin-left: auto; padding-left: 1em; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>@TITLE@: cue match score over time</h1>
<p class="help">Drag across the chart to zoom &middot; wheel zooms, shift+wheel pans &middot;
double-click or 0 resets &middot; Backspace goes back &middot; &larr;/&rarr; pan &middot;
drag the red line to move the threshold (t resets it) &middot; drag or resize the window in the strip below
&middot; click a peak to jump to it &middot; alt-click a series to show only that one</p>
<div class="bar">
  <button type="button" id="back">back</button>
  <button type="button" id="reset">whole episode</button>
  <button type="button" id="thresh-reset">reset threshold</button>
  <span id="viewinfo"></span>
</div>
<div class="bar" id="toggles">
  <button type="button" id="all">all</button>
  <button type="button" id="none">none</button>
</div>
<div class="layout">
  <div class="charts">
    <canvas id="main"></canvas>
    <canvas id="overview"></canvas>
  </div>
  <div id="peaks"></div>
</div>
<div id="tooltip" hidden></div>
<script type="application/json" id="cue-data">@PAYLOAD@</script>
<script>
@SCRIPT@
</script>
</body>
</html>
"""


def build_html(
    series: Sequence[Series], bucket_s: float, thresh: float, title: str, duration: float | None = None
) -> str:
    """One self-contained interactive page: the scores inline as JSON, and
    plot.js inline as its script."""
    if duration is None:
        duration = max((len(s.ys) for s in series), default=1) * bucket_s
    payload = {
        "title": title,
        "bucket_s": bucket_s,
        "thresh": thresh,
        "duration": duration,
        "series": [
            {
                "label": s.label,
                "colour": PALETTE[i % len(PALETTE)],
                "spacing_s": s.spacing_s,
                "scores": encode_scores(s.ys),
            }
            for i, s in enumerate(series)
        ],
    }
    # No "<" at all, so no markup: "\u003c" is still "<" to JSON. Escaping "</"
    # alone would miss "<!--<script", after which the real </script> doesn't
    # close the element.
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    script = resources.files(__package__).joinpath("plot.js").read_text(encoding="utf-8")
    return PAGE_TEMPLATE.replace("@TITLE@", html.escape(title)).replace("@PAYLOAD@", data).replace("@SCRIPT@", script)


def output_format(path: str) -> str:
    """svg for a .svg path, otherwise html."""
    return "svg" if path.lower().endswith(".svg") else "html"


# ---------------------------------------------------------------- audio


def cue_series(hay: match.Audio, label: str, needle: match.Audio, bucket_s: float, thresh: float) -> Series:
    score = match.similarity(hay, needle)
    spacing = max(needle.size, LABEL_SPACING_S * match.RATE)
    return Series(
        label,
        bucket_max(score, max(1, round(bucket_s * match.RATE))).tolist(),
        peaks_above(score, match.RATE, thresh, spacing),
        spacing_s=spacing / match.RATE,
    )


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="matrilysin plot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("episode", help="the episode audio")
    ap.add_argument("cues", nargs="+", metavar="CUE", help="cue clip(s), one series each")
    ap.add_argument("--quarters", action="store_true", help="also plot the first and last quarter of each cue")
    ap.add_argument(
        "--thresh",
        type=float,
        default=match.DEFAULT_THRESH,
        help="threshold line, and the floor for labelled peaks (default: %(default)s)",
    )
    ap.add_argument(
        "--bucket",
        type=float,
        help="seconds per plotted point; the max score in each is kept (default: 0.05 for HTML, 1 for SVG)",
    )
    ap.add_argument(
        "-o",
        "--output",
        help="file to write: .svg for a static SVG, otherwise the interactive HTML page "
        "(default: <episode stem>-cues.html here)",
    )
    args = ap.parse_args(argv)

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: decoding needs it.")
    out = args.output or os.path.splitext(os.path.basename(args.episode))[0] + "-cues.html"
    fmt = output_format(out)
    bucket = args.bucket or default_bucket(fmt)
    try:
        hay = audio.decode(args.episode)
        series: list[Series] = []
        for path in args.cues:
            name, needle = os.path.basename(path), audio.decode(path)
            clips = [(name, needle)]
            if args.quarters:
                q = needle.size // 4
                clips += [(f"{name} first ¼", needle[:q]), (f"{name} last ¼", needle[needle.size - q :])]
            for label, clip in clips:
                print(f"matching {label}", flush=True)
                series.append(cue_series(hay, label, clip, bucket, args.thresh))
    except RuntimeError as err:
        sys.exit(str(err))
    with open(out, "w", encoding="utf-8") as f:
        if fmt == "svg":
            f.write(build_svg(series, bucket, args.thresh))
        else:
            f.write(
                build_html(series, bucket, args.thresh, os.path.basename(args.episode), duration=hay.size / match.RATE)
            )
    print(f"wrote {out}")
    for s in series:
        print(f"  {s.label}: " + (", ".join(f"{plan.fmt_ts(t)} ({v:.2f})" for t, v in s.peaks) or "no peak"))


if __name__ == "__main__":
    main()
