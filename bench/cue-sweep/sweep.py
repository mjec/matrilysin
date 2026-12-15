"""Sweep matrilysin cue's find_clip over a trial's real audio.

    npm run bench -- TRIAL_DIR OUT_DIR
    uv run python bench/cue-sweep/summarize.py OUT_DIR/runs.csv > OUT_DIR/tables.md

TRIAL_DIR is a `matrilysin trial` workdir whose episodes were reviewed: it needs
TRIAL_DIR/cues/, and for each show in CASES, TRIAL_DIR/SHOW/episodes/ and
TRIAL_DIR/SHOW/results/ with verdicts. No audio is in the repo, so this runs only
where such a workdir is; on the shows in CASES it takes about half an hour.

Run it before and after changing how cue finds clips, and compare: a change
should keep every cue's recall, not add extras, and not move an edge outward.

Ground truth is where the hand-trimmed cue clips matched in the trial's results
(re-located against today's decode). For each cue, occurrences are stated with
known errors in time and length, and each clip find_clip gives is scored on:

  - whether it gave a clip at all
  - its edges against the hand clip's (dstart, dend: + is later)
  - recall: the hand clip's strong matches (>= STRONG) it also matches, over every
    episode of the show, not just the ones stated
  - extras: its matches nowhere near a hand-clip match; near_weak: those near a
    hand-clip match under STRONG, whose status is unknown

Writes OUT_DIR/runs.csv, one row per run.
"""

import argparse
import csv
import dataclasses
import glob
import hashlib
import json
import os
import random
import time
from typing import Any

import numpy as np

from matrilysin import audio, cue, match
from matrilysin.match import RATE

STRONG = 0.8
NEAR_S = 1.0
RELOCATE_S = 0.5
MERGE_S = 5.0  # last-quarter rescues closer than this are one cue
RESCUE = 0.95  # a last-quarter rescue this good counts as a cue

# (show, kind, how truth is found): "matches" uses the hand clip's whole matches;
# "partial" also its last-quarter rescues, for a cue mostly talked over.
CASES = [
    ("money-stuff", "head", "matches"),
    ("money-stuff", "end", "matches"),
    ("money-stuff", "tail", "matches"),
    ("money-stuff", "begin", "partial"),
    ("behind-the-bastards", "begin", "matches"),
    ("behind-the-bastards", "bumper", "matches"),
]


@dataclasses.dataclass
class Case:
    show: str
    kind: str
    hand: np.ndarray  # the hand clip
    strong: list[tuple[str, float]]  # (episode file, hand clip start)
    weak: list[tuple[str, float]]


def log(**kw: Any) -> None:
    print(json.dumps(kw), flush=True)


def relocate(hay: np.ndarray, needle: np.ndarray, t: float) -> tuple[float, float]:
    """The best start for needle within RELOCATE_S of t, and its score."""
    lo = max(0, round((t - RELOCATE_S) * RATE))
    hi = min(hay.size, round((t + RELOCATE_S) * RATE) + needle.size)
    k, score = cue.best_score(hay[lo:hi], needle)
    return (lo + k) / RATE, score


def load_case(trial: str, show: str, kind: str, how: str, eps: dict[str, np.ndarray]) -> Case:
    strong: list[tuple[str, float]] = []
    weak: list[tuple[str, float]] = []
    hand: np.ndarray | None = None
    for path in sorted(glob.glob(f"{trial}/{show}/results/*.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        if r.get("verdict") != "good" or kind not in r["settings"]["cues"]:
            continue
        if hand is None:
            hand = audio.decode(os.path.join(trial, "cues", os.path.basename(r["settings"]["cues"][kind])))
        file = f"{trial}/{show}/episodes/{os.path.basename(path)[:-5]}.mp3"
        if file not in eps:
            eps[file] = audio.decode(file)
        hay = eps[file]
        starts = [(m["start"], m["score"]) for m in r["matches"][kind]]
        if how == "partial":
            q = hand.size // 4
            groups: list[list[dict[str, float]]] = []
            for p in sorted(r["partials"]["begin"], key=lambda p: p["start"]):
                if groups and p["start"] - groups[-1][-1]["start"] < MERGE_S:
                    groups[-1].append(p)
                else:
                    groups.append([p])
            for g in groups:
                best = max(g, key=lambda p: p["score"])
                t = best["start"] - (hand.size - q) / RATE
                if best["score"] >= RESCUE and all(abs(t - s) > NEAR_S for s, _ in starts):
                    starts.append((t, STRONG))
        for t, score in starts:
            # Locate with the hand clip's far quarter where it is talked over.
            needle = hand[hand.size - hand.size // 4 :] if how == "partial" else hand
            shift = (hand.size - needle.size) / RATE
            at, got = relocate(hay, needle, t + shift)
            (strong if score >= STRONG else weak).append((file, at - shift))
            if score >= STRONG and got < 0.8:  # noqa: PLR2004
                log(warn="relocate", show=show, kind=kind, file=os.path.basename(file), t=t, got=round(got, 2))
    assert hand is not None
    return Case(show, kind, hand, strong, weak)


def spread(occs: list[tuple[str, float]], n: int) -> list[tuple[str, float]]:
    """n occurrences, round-robin over episodes so they come from as many as can."""
    by_file: dict[str, list[tuple[str, float]]] = {}
    for o in occs:
        by_file.setdefault(o[0], []).append(o)
    out: list[tuple[str, float]] = []
    while len(out) < n and any(by_file.values()):
        for f in list(by_file):
            if by_file[f] and len(out) < n:
                out.append(by_file[f].pop(0))
    return out


SCANS: dict[str, dict[str, list[match.Match]]] = {}


def scan(clip: np.ndarray, files: list[str], eps: dict[str, np.ndarray]) -> dict[str, list[match.Match]]:
    key = hashlib.sha1(np.ascontiguousarray(clip).tobytes()).hexdigest()
    if key not in SCANS:
        SCANS[key] = {f: match.find_cue(eps[f], clip, RATE, STRONG)[0] for f in files}
    return SCANS[key]


def run(  # noqa: PLR0913, PLR0917
    case: Case,
    eps: dict[str, np.ndarray],
    grid: str,
    occs: list[tuple[str, float]],
    errors: list[float],
    length_factor: float,
    slop: float,
    extra: dict[str, Any],
) -> dict[str, Any]:
    hand_s = case.hand.size / RATE
    length = hand_s * length_factor
    row: dict[str, Any] = {
        "show": case.show,
        "kind": case.kind,
        "grid": grid,
        "n": len(occs),
        "errors": " ".join(f"{e:+.2f}" for e in errors),
        "max_abs_error": max(abs(e) for e in errors),
        "length_factor": length_factor,
        "slop": slop,
        "hand_s": round(hand_s, 3),
        **extra,
    }
    given = [(f"{os.path.basename(f)[:10]}@{t + e:.2f}", f, t + e) for (f, t), e in zip(occs, errors, strict=True)]
    try:
        windows = cue.windows_for(eps, given, length, slop)
        clip = cue.find_clip(windows, length)
    except cue.CueError as err:
        return {**row, "outcome": "error", "detail": str(err)[:160]}
    dstarts = [clip.at[i] - t for i, (_, t) in enumerate(occs)]
    dstart = dstarts[clip.source]
    clip_s = clip.samples.size / RATE
    files = sorted({f for f, _ in case.strong + case.weak})
    found = scan(clip.samples, files, eps)
    hit = 0
    for f, t in case.strong:
        if any(abs(m.start - (t + dstart)) <= NEAR_S for m in found[f]):
            hit += 1
    extras: list[str] = []
    near_weak = 0
    for f, ms in found.items():
        for m in ms:
            if any(ff == f and abs(m.start - (t + dstart)) <= NEAR_S for ff, t in case.strong):
                continue
            if any(ff == f and abs(m.start - (t + dstart)) <= NEAR_S for ff, t in case.weak):
                near_weak += 1
            else:
                extras.append(f"{os.path.basename(f)[:10]}@{m.start:.1f}({m.score:.2f})")
    return {
        **row,
        "outcome": "ok",
        "clip_s": round(clip_s, 3),
        "dstart": round(dstart, 3),
        "dend": round(dstart + clip_s - hand_s, 3),
        "dstart_spread": round(max(dstarts) - min(dstarts), 3),
        "self_score": round(clip.score, 3),
        "recall": f"{hit}/{len(case.strong)}",
        "recall_frac": round(hit / len(case.strong), 3),
        "extras": len(extras),
        "near_weak": near_weak,
        "extra_list": " ".join(extras[:12]),
        "notes": " | ".join(clip.notes),
    }


LOGGED = ("kind", "grid", "errors", "length_factor", "slop", "outcome", "dstart", "dend", "recall", "extras")


def sweep_case(case: Case, eps: dict[str, np.ndarray], rows: list[dict[str, Any]], t0: float) -> None:
    """Every grid for one cue, appending a row per run to rows."""
    occs3 = spread(case.strong, 3)

    def go(grid: str, occs: list[tuple[str, float]], errors: list[float], lf: float, slop: float, **extra: Any) -> None:
        r = run(case, eps, grid, occs, errors, lf, slop, extra)
        rows.append(r)
        log(t=round(time.monotonic() - t0), **{k: r.get(k) for k in LOGGED})

    for off in (-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3):
        for lf in (0.5, 0.75, 1, 1.5, 2):
            go("bias", occs3, [off] * 3, lf, 2.0)
    for amp in (0.5, 1, 2, 3):
        for slop in (2.0, 4.0):
            for seed in range(5):
                rng = random.Random(f"{case.show}{case.kind}{amp}{seed}")
                go("jitter", occs3, [rng.uniform(-amp, amp) for _ in range(3)], 1, slop, amp=amp, seed=seed)
    for n in (2, 3, 5):
        occs = spread(case.strong, n)
        for seed in range(3):
            rng = random.Random(f"{case.show}{case.kind}n{n}{seed}")
            go("count", occs, [rng.uniform(-1, 1) for _ in occs], 1, 2.0, amp=1, seed=seed)


def write_rows(path: str, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trial", metavar="TRIAL_DIR")
    ap.add_argument("out", metavar="OUT_DIR")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for show, kind, how in CASES:
        # Episodes are decoded per cue and dropped after, to bound memory.
        eps: dict[str, np.ndarray] = {}
        case = load_case(args.trial, show, kind, how, eps)
        log(case=f"{show}/{kind}", strong=len(case.strong), weak=len(case.weak), hand_s=case.hand.size / RATE)
        sweep_case(case, eps, rows, t0)
        write_rows(os.path.join(args.out, "runs.csv"), rows)
    log(done=len(rows), seconds=round(time.monotonic() - t0), distinct_clips=len(SCANS))


if __name__ == "__main__":
    main()
