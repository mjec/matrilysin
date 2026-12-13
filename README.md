# matrilysin

Cut podcast ad breaks that are bounded by recurring cue sounds (bumpers).

A podcast that marks its ad breaks with the same short sound every episode can
have them found by cross-correlation and cut without re-encoding. No speech
recognition or language model is involved, and ads without cues stay in.

## Commands

- `matrilysin fetch`: one pass over each show's feed. It cuts new episodes,
  serves them from a directory of static files, and writes a rewritten feed
  that points at them. Run it on a timer.
- `matrilysin trial`: a do-nothing script that samples episodes from each show's
  feed, matches its cue clips, cuts, and walks you through checking each cut.
- `matrilysin plot`: cue match score against time for one episode, as an
  interactive HTML page, for choosing and trimming cue clips.

All three need [uv](https://docs.astral.sh/uv/) and `ffmpeg` (fetch also
`ffprobe`, which comes with it). Run them from the repository root:

```sh
uv run matrilysin fetch --workdir ~/shows --out /srv/feeds --base-url https://feeds.example/
uv run matrilysin trial --workdir ~/cue-trial
uv run matrilysin plot episode.mp3 cues/begin.wav cues/end.wav --quarters
```

Tests:

```sh
uv run python -m unittest discover -s tests -v
node --test tests/plot.test.js
```

Smoke tests run `audio.py` against a real ffmpeg and ffprobe, which must be on
PATH:

```sh
uv run python -m unittest discover -s smoke -t . -v
```

Type checking (pyright for Python, tsc over plot.js's JSDoc types) and
linting (ruff, eslint) need Node's dev dependencies:

```sh
npm ci
npm run check   # typecheck, lint, test
```

## AI Usage

Code was produced with significant input from Claude Code Opus 5.5. Commits made
using Claude have that recoreded in the `co-authored-by` trailer. This
represents my actual approach to working with Claude: as a pairing partner, with
coauthorship.

This project is designed for home use by me with very low stakes, and the coding
standards represent that.

## License and copyright

As this code was produced with AI, I **expressly do not warrant** that copyright
in the code is owned by named contributors to this repository. To the extent
that copyright is owned by named contributors, those works are licensed under
GPL v3.0 or later, as described in [LICENSE](LICENSE).

If part or all of this code is intellectual property owned by a person not a
named contributor to this repository, responsibility for infringement falls to
the person making a copy of or otherwise using this repository. Do so at your
own risk.
