"""Tables from sweep.py's runs.csv, as markdown on stdout.

uv run python bench/cue-sweep/summarize.py OUT_DIR/runs.csv > OUT_DIR/tables.md
"""

import argparse
import csv
import statistics
from collections import defaultdict
from typing import Any

Row = dict[str, Any]
Cue = tuple[str, str]  # (show, kind)


def cell(r: Row) -> str:
    """One run: its edges and recall, or "no" and why it gave no clip."""
    if r["outcome"] != "ok":
        d = r["detail"]
        why = "align" if "is not at" in d else "agree" if "agree" in d else "other"
        return f"no: {why}"
    rec = "" if r["recall_frac"] == "1.0" else f" r{r['recall']}"
    x = f" +{r['extras']}x" if r["extras"] != "0" else ""
    return f"{float(r['dstart']):+.2f}/{float(r['dend']):+.2f}{rec}{x}"


def of(rows: list[Row], cue: Cue, grid: str) -> list[Row]:
    return [r for r in rows if (r["show"], r["kind"]) == cue and r["grid"] == grid]


def bias(rows: list[Row], cues: list[Cue]) -> None:
    print("## Bias: every time off by the same amount\n")
    print("Cell: clip start/end against the hand clip's, in s (+ later), then r = recall")
    print("over all the show's episodes if under 100%, and +Nx = N extra matches.")
    print("no: align: an occurrence's cue wasn't found; no: agree: they never agreed long enough.\n")
    for cue in cues:
        rs = of(rows, cue, "bias")
        lfs = list(dict.fromkeys(r["length_factor"] for r in rs))
        print(f"### {cue[0]} {cue[1]} (hand clip {rs[0]['hand_s']} s)\n")
        print("| off \\ length | " + " | ".join(f"x{lf}" for lf in lfs) + " |")
        print("|---|" + "---|" * len(lfs))
        by: dict[str, dict[str, str]] = defaultdict(dict)
        for r in rs:
            by[r["errors"].split()[0]][r["length_factor"]] = cell(r)
        for off, cells in by.items():
            print(f"| {off} | " + " | ".join(cells.get(lf, "") for lf in lfs) + " |")
        print()


def jitter(rows: list[Row], cues: list[Cue]) -> None:
    print("## Jitter: each time off by a random amount within +/-amp (5 seeds)\n")
    print("| cue | amp | slop | clips | recall (min) | extras (max) | dstart range | dend range |")
    print("|---|---|---|---|---|---|---|---|")
    for cue in cues:
        groups: dict[tuple[str, str], list[Row]] = defaultdict(list)
        for r in of(rows, cue, "jitter"):
            groups[(r["amp"], r["slop"])].append(r)
        for (amp, slop), rs in groups.items():
            ok = [r for r in rs if r["outcome"] == "ok"]
            if ok:
                rec = min(float(r["recall_frac"]) for r in ok)
                ext = max(int(r["extras"]) for r in ok)
                ds = [float(r["dstart"]) for r in ok]
                de = [float(r["dend"]) for r in ok]
                tail = f"{rec:.0%} | {ext} | {min(ds):+.2f} to {max(ds):+.2f} | {min(de):+.2f} to {max(de):+.2f}"
            else:
                tail = "- | - | - | -"
            print(f"| {cue[0]} {cue[1]} | +/-{amp} | {slop} | {len(ok)}/{len(rs)} | {tail} |")
    print()


def count(rows: list[Row], cues: list[Cue]) -> None:
    print("## Count: how many occurrences given (times within +/-1 s, 3 seeds)\n")
    print("| cue | n | clips | recall (min) | extras (max) | clip length (median) |")
    print("|---|---|---|---|---|---|")
    for cue in cues:
        groups: dict[str, list[Row]] = defaultdict(list)
        for r in of(rows, cue, "count"):
            groups[r["n"]].append(r)
        for n, rs in groups.items():
            ok = [r for r in rs if r["outcome"] == "ok"]
            if ok:
                tail = (
                    f"{min(float(r['recall_frac']) for r in ok):.0%} | {max(int(r['extras']) for r in ok)} | "
                    f"{statistics.median(float(r['clip_s']) for r in ok):.2f} s"
                )
            else:
                tail = "- | - | -"
            print(f"| {cue[0]} {cue[1]} | {n} | {len(ok)}/{len(rs)} | {tail} |")
    print()


def extras(rows: list[Row], cues: list[Cue]) -> None:
    print("## Every distinct extra match, per cue\n")
    for cue in cues:
        seen: dict[str, int] = defaultdict(int)
        for r in rows:
            if (r["show"], r["kind"]) == cue and r.get("extra_list"):
                for x in r["extra_list"].split():
                    seen[x.split("(")[0]] += 1
        if seen:
            print(f"- {cue[0]} {cue[1]}: " + ", ".join(f"{k} x{v}" for k, v in sorted(seen.items())))
    print()


def errors(rows: list[Row]) -> None:
    print("## Errors, by message\n")
    errs: dict[str, int] = defaultdict(int)
    for r in rows:
        if r["outcome"] != "ok":
            errs[f"{r['show']} {r['kind']}: " + r["detail"].split(":")[0][:90]] += 1
    for k, v in sorted(errs.items()):
        print(f"- {k} x{v}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", metavar="RUNS_CSV")
    args = ap.parse_args()
    with open(args.runs, encoding="utf-8") as f:
        rows: list[Row] = list(csv.DictReader(f))
    cues: list[Cue] = list(dict.fromkeys((r["show"], r["kind"]) for r in rows))
    bias(rows, cues)
    jitter(rows, cues)
    count(rows, cues)
    extras(rows, cues)
    errors(rows)


if __name__ == "__main__":
    main()
