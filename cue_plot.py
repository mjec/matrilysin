#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "scipy>=1.13"]
# ///
"""Plot cue match score against time for one episode, as a self-contained SVG.

For comparing cue clips by eye: a short clip against a long one, or a clip against
its own quarters (--quarters adds the first and last quarter of each cue).

    uv run cue_plot.py episode.mp3 cues/begin.wav cues/end.wav --quarters -o out.svg

Each series is the normalised cross-correlation score (see cue_trial.similarity)
at every lag, reduced to the maximum per bucket (default 1 s) so a narrow peak is
never lost to downsampling. Open the SVG in any browser. Needs ffmpeg on PATH.
"""
import argparse
import html
import os
import shutil
import sys
from dataclasses import dataclass

import numpy as np
import scipy.signal as signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cue_trial  # noqa: E402

PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7A7A00", "#444444")
TICK_STEPS = (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
MAX_TICKS = 24


@dataclass(frozen=True)
class Series:
    label: str
    ys: list  # score per bucket
    peaks: list  # [(seconds, score)] of peaks at or above the threshold


# ---------------------------------------------------------------- pure logic


def bucket_max(score, size):
    """The maximum of each run of size samples; the last run may be short."""
    score = np.asarray(score)
    if score.size == 0:
        return score
    return np.maximum.reduceat(score, np.arange(0, score.size, size))


def peaks_above(score, rate, thresh, distance):
    """[(seconds, score)] of local maxima scoring thresh or more, at least distance
    samples apart (a cue's length, so its own shoulders are not separate peaks)."""
    idx, _ = signal.find_peaks(score, distance=distance)
    return [(float(k) / rate, float(score[k])) for k in idx if score[k] >= thresh]


def ticks(duration):
    """Tick times in seconds from 0: the smallest round step giving few enough ticks
    (every 5 minutes for a typical episode)."""
    step = next((s for s in TICK_STEPS if duration / s <= MAX_TICKS), TICK_STEPS[-1])
    return list(range(0, int(duration) + 1, step))


def build_svg(series, bucket_s, thresh, width=1600, height=520):
    """SVG text for the series; x is seconds from the start, y is score 0 to 1."""
    left, right, top, bottom = 56, 16, 16, 40
    legend_row = 18
    legend_h = legend_row * len(series) + 8
    total_h = height + legend_h
    pw, ph = width - left - right, height - top - bottom
    duration = max((len(s.ys) for s in series), default=1) * bucket_s

    def x(seconds):
        return left + pw * seconds / duration

    def y(score):
        return top + ph * (1 - score)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{total_h}" '
           f'viewBox="0 0 {width} {total_h}" font-family="sans-serif" font-size="12">',
           f'<rect width="{width}" height="{total_h}" fill="white"/>']
    for i in range(6):
        v = i / 5
        out.append(f'<line x1="{left}" y1="{y(v):.1f}" x2="{left + pw}" y2="{y(v):.1f}" stroke="#ddd"/>')
        out.append(f'<text x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    for t in ticks(duration):
        out.append(f'<line x1="{x(t):.1f}" y1="{top}" x2="{x(t):.1f}" y2="{top + ph}" stroke="#eee"/>')
        out.append(f'<text x="{x(t):.1f}" y="{top + ph + 16}" text-anchor="middle">{cue_trial.fmt_ts(t)}</text>')
    out.append(f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
    out.append(f'<line x1="{left}" y1="{y(thresh):.1f}" x2="{left + pw}" y2="{y(thresh):.1f}" '
               f'stroke="#c00" stroke-dasharray="6 4"/>')
    out.append(f'<text x="{left + pw - 4}" y="{y(thresh) - 4:.1f}" text-anchor="end" fill="#c00">'
               f'thresh {thresh:g}</text>')
    for i, s in enumerate(series):
        colour = PALETTE[i % len(PALETTE)]
        points = " ".join(f"{x(j * bucket_s):.1f},{y(v):.1f}" for j, v in enumerate(s.ys))
        out.append(f'<polyline points="{points}" fill="none" stroke="{colour}" stroke-width="1.2"/>')
        for seconds, score in s.peaks:
            out.append(f'<text x="{x(seconds):.1f}" y="{y(score) - 4:.1f}" text-anchor="middle" '
                       f'fill="{colour}">{cue_trial.fmt_ts(seconds)} {score:.2f}</text>')
        ly = height + 8 + legend_row * i + 10
        out.append(f'<line x1="{left}" y1="{ly - 4}" x2="{left + 28}" y2="{ly - 4}" stroke="{colour}" '
                   f'stroke-width="3"/>')
        out.append(f'<text x="{left + 36}" y="{ly}">{html.escape(s.label, quote=False)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- audio


# Label at most one peak per series in this many seconds: a rhythmic bumper also
# scores well a beat either side of its real position, which would bury the label.
LABEL_SPACING_S = 10


def cue_series(hay, label, needle, bucket_s, thresh):
    score = cue_trial.similarity(hay, needle)
    spacing = max(needle.size, LABEL_SPACING_S * cue_trial.RATE)
    return Series(label, bucket_max(score, round(bucket_s * cue_trial.RATE)).tolist(),
                  peaks_above(score, cue_trial.RATE, thresh, spacing))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", help="the episode audio")
    ap.add_argument("cues", nargs="+", metavar="CUE", help="cue clip(s), one series each")
    ap.add_argument("--quarters", action="store_true",
                    help="also plot the first and last quarter of each cue")
    ap.add_argument("--thresh", type=float, default=cue_trial.DEFAULT_THRESH,
                    help="threshold line, and the floor for labelled peaks (default: %(default)s)")
    ap.add_argument("--bucket", type=float, default=1.0,
                    help="seconds per plotted point; the max score in each is kept (default: %(default)s)")
    ap.add_argument("-o", "--output", help="SVG to write (default: <episode stem>-cues.svg here)")
    args = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH: decoding needs it.")
    out = args.output or os.path.splitext(os.path.basename(args.episode))[0] + "-cues.svg"
    try:
        hay = cue_trial.decode(args.episode)
        series = []
        for path in args.cues:
            name, needle = os.path.basename(path), cue_trial.decode(path)
            clips = [(name, needle)]
            if args.quarters:
                q = needle.size // 4
                clips += [(f"{name} first ¼", needle[:q]), (f"{name} last ¼", needle[needle.size - q:])]
            for label, clip in clips:
                print(f"matching {label}", flush=True)
                series.append(cue_series(hay, label, clip, args.bucket, args.thresh))
    except RuntimeError as err:
        sys.exit(str(err))
    with open(out, "w", encoding="utf-8") as f:
        f.write(build_svg(series, args.bucket, args.thresh))
    print(f"wrote {out}")
    for s in series:
        print(f"  {s.label}: " + (", ".join(f"{cue_trial.fmt_ts(t)} ({v:.2f})" for t, v in s.peaks) or "no peak"))


if __name__ == "__main__":
    main()
