# matrilysin

Cut podcast ad breaks that are bounded by recurring cue sounds (bumpers).

A podcast that marks its ad breaks with the same short sound every episode can
have them found by cross-correlation and cut without re-encoding. No speech
recognition or language model is involved, and ads without cues stay in.

So far this is two tools for trying cues against real episodes:

- `cue-trial`: a do-nothing script that samples episodes from each show's
  feed, matches its cue clips, cuts, and walks you through checking each cut.
- `cue-plot`: cue match score against time for one episode, as an
  interactive HTML page, for choosing and trimming cue clips.

Both need [uv](https://docs.astral.sh/uv/) and `ffmpeg`. They're the
`matrilysin` package's commands; run them from the repository root:

```sh
uv run cue-trial --workdir ~/cue-trial
uv run cue-plot episode.mp3 cues/begin.wav cues/end.wav --quarters
```

Tests:

```sh
uv run python -m unittest discover -s tests -v
node --test tests/plot.test.js
```

Type checking (pyright for Python, tsc over plot.js's JSDoc types) and
linting (ruff, eslint) need Node's dev dependencies:

```sh
npm ci
npm run check   # typecheck, lint, test
```

## Open questions

- **Language.** Python was the right choice for working out the matcher, and
  it has numpy. But building and deploying it is clumsier than shipping a
  single binary. Go would give us easy static binaries from CI. Rust would give
  us those too, plus WebAssembly, so the browser could run the same matcher and
  cutter interactively, growing `cue-plot` into a tuning tool. To decide
  before the fetcher is written, since that's the bulk of the new code.
- **Title filter.** The fetcher needs a per-feed title regex filter. Still open:
  whether it supports `include` as well as `exclude`, and whether filtered
  episodes are dropped from the feed or published uncut.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
