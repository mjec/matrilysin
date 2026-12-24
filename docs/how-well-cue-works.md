# How well cue works

`matrilysin cue` was tested by sweeping it over real audio from an earlier
trial: two shows (Money Stuff, 5 episodes; Behind the Bastards, 7) and six
cues whose hand-trimmed clips the trial had already checked. This page says
what that found and how to run it again.

## The test

For each cue, [`bench/cue-sweep/sweep.py`](../bench/cue-sweep/sweep.py) gives `cue` three occurrences, with the
stated times and length off by known amounts, then matches the clip it makes
against **every** episode of the show. 94 runs per cue, 564 in all, in three
grids:

- **bias:** every time off by the same amount, −3 to +3 s, crossed with a
  stated length of ×0.5 to ×2 the real one.
- **jitter:** each time off by its own random amount within ±0.5, 1, 2 or 3 s,
  at `--slop` 2 and 4.
- **count:** 2, 3 or 5 occurrences, within ±1 s.

Each clip is scored against the hand clip's matches, which are the ground
truth:

- **recall:** how many of the hand clip's matches it also finds;
- **extras:** matches it finds where the hand clip found none;
- **edges:** how far its start and end are from the hand clip's.

## What it found

As of the bridging change (`BRIDGE = 0.4`), with times within a second and a
length at least the cue's:

| Cue                                        | Result                                                                                                       |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| Money Stuff head (7.5 s)                   | Every cue, nothing else. The clip is the first 4.3 s: the tail differs between episodes.                     |
| Money Stuff end (2.1 s)                    | Every cue, nothing else. Fails, safely, if times are stated late.                                            |
| Money Stuff tail (4.4 s)                   | Every cue, nothing else.                                                                                     |
| Money Stuff begin (3.9 s, talked over)     | 9–10 of 12 whole-clip, against the hand clip's 3. Every extra is a real cue a beat off.                      |
| Behind the Bastards begin (3.9 s)          | Every cue, nothing else.                                                                                     |
| Behind the Bastards bumper (3.4 s, sparse) | 80 of 94 runs gave a clip, each finding all 16 bumpers, typically with one extra in an episode's first 30 s. |

No clip reached past the cue on the edge that places the cut. Where an edge
moved, it moved inward, leaving bumper in.

Matching either polarity left all but one of the 564 runs finding the same cues;
that one, with times up to 2 s off, found 9 begins instead of 10. It also found
two bumpers that had been missed, played upside down before the last ad break
of two episodes: they count as extras in the sweep, as the hand clip's results
are from before.

**What goes wrong outside that range:**

- **Early times with a short length** can lock the clip onto a nearby
  recurring sound, such as theme music. Its scores at your times look fine, but
  the per-episode counts are uneven. See [Reading cue's report](reading-cues-report.md).
- **Late times on a short cue** fail with "not found", which is safe.
- **A sparse cue with a too-short length** gave a clip of one hit, 1–1.6 s,
  matching in 24–28 places. Most were in ad breaks, but not all were checked.

So state times a little early, give a length at least the cue's, and listen to
the starred matches.

## Running it

You need a reviewed trial workdir: `matrilysin trial` run over the shows, with
verdicts given. It isn't in the repository, because it's audio.

```sh
npm run bench -- ~/cue-trial ~/cue-sweep-out          # about 30 minutes
uv run python bench/cue-sweep/summarize.py ~/cue-sweep-out/runs.csv > ~/cue-sweep-out/tables.md
```

The shows and cues to sweep are `CASES` at the top of `sweep.py`; change them
for other shows. Only episodes marked good count as ground truth.

**When changing how `cue` finds clips,** run it on `main` and on your branch,
and compare `runs.csv`. A change should keep every cue's recall, add no
extras, and move no edge outward. If a number gets worse, explain it. Money
Stuff begin's beat-shifted "extras" are the known example of one that isn't a
real regression.
