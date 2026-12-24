# AGENTS.md

Guidance for those working in this repo.

## What this is

matrilysin cuts podcast ad breaks that are bounded by recurring cue sounds
(bumpers), by normalised cross-correlation against short cue clips. No speech
recognition, no LLM. See README.md.

**The one rule that decides everything:** a missed ad is fine; cut content is
not. Every ambiguity resolves to leaving audio in. A change that cuts more
needs evidence it never cuts show content.

`src/matrilysin/plan.py`'s docstring is the spec for the cut planner. Read it
before changing how cuts are planned, and keep it in step with the code.

`docs/` is how to use it, and changes with the code it describes, in the same
commit. `docs/config.md` documents every `config.toml` setting, and holds
`CONFIG_TOML_EXAMPLE` verbatim: `tests/test_config.py` fails if a setting,
a default or the example drifts from `config.py`.

## Layout

The package is `src/matrilysin/`, built with uv_build. The first nine modules
are shared by the subcommands; the rest are the command and the subcommands.

- `match.py`: the matcher. Normalised cross-correlation of a cue clip against
  episode audio, and the peaks that count as matches.
- `plan.py`: the cut planner, from matches to cuts. Its docstring is the spec.
- `feed.py`: parsing a podcast feed into episodes.
- `net.py`: fetching a feed and downloading an episode, as untrusted input:
  http or https only, redirects included, with a size cap and a deadline.
- `local.py`: a show's episodes from a directory of audio files in place of a
  feed (config.toml's `dir`), copying one in, and a feed made for them for
  fetch to rewrite.
- `audio.py`: the ffprobe and ffmpeg calls, to check a file is an episode's
  audio, to decode, and to stream-copy cuts.
- `cover.py`: the cover fetch serves for a show: upstream's art or our own, with
  an overlay such as `matrilysin.png` (package data), drawn by ffmpeg.
- `breaks.py`: one episode's breaks: decode the cue and ad clips once, then
  match them against an episode's samples and plan its cuts. No files but the
  clips.
- `config.py`: config.toml: the shows under `[shows.NAME]`, the settings they
  share under `[defaults]`, and fetch's limits under `[fetch]`: loading,
  validation and the exclude filter.
- `cli.py`: the `matrilysin` command, which hands each subcommand its
  arguments. Each subcommand's module has `main(argv)` and its own argparse
  parser.
- `fetch.py`: `matrilysin fetch`, the fetcher: one unattended pass per run,
  with state per show and one-line JSON logs. Its docstring says what it does
  with new, excluded, failed and old episodes.
- `trial.py`: `matrilysin trial`, the do-nothing trial: sampling, the steps
  and the prompts.
- `plot.py`: `matrilysin plot`, the interactive score-vs-time page. It inlines
  `plot.js` (package data) into the HTML as-is, so there is no JS build: types
  live in JSDoc and `tsc` only checks (`noEmit`). Don't convert it to `.ts`
  without deciding on a build step first.
- `cue.py`: `matrilysin cue`, cutting a cue clip from rough times it was heard:
  lining the occurrences up, keeping what they share, and checking the clip
  against every episode given or in `--dir`. `--feed` samples a feed into it.
- `repeats.py`: `matrilysin repeats`, finding what plays more than once across
  episodes, by fingerprint, and cutting a clip of each for a person to pick the
  ads from. It never writes to a show's `ads` or its config.

`tests/` has one test file per module: stdlib `unittest` for Python, and
`node --test` for the JS. `test_plot_js.py` runs the JS tests from unittest,
and skips them if Node is missing. Tests import the installed package
(`uv sync` installs it editable), never through `sys.path`.

`smoke/` holds tests against real external tools: `audio.py` and `cover.py`
against ffmpeg, and `matrilysin fetch`'s self-test and one pass over a
generated episode. They are kept out of `tests/` so the unit tests stay fast
and need nothing but Python and Node. They fail, rather than skip, without
ffmpeg, and make their audio with ffmpeg's lavfi source: never commit audio for
them. CI runs them in their own job; `npm run check` does not.

`bench/cue-sweep/` sweeps `cue`'s `find_clip` over a reviewed trial's real
audio: hundreds of runs with stated times and lengths off by known amounts,
each clip scored for recall and extra matches over every episode. **Run it
before and after changing how `cue` finds clips**, and compare: that's the
evidence a change keeps every cue and doesn't add matches. It needs a trial
workdir that isn't in the repo, so neither CI nor `npm run check` runs it;
lint and pyright do check it.

## Commands

Python goes through uv, never a global interpreter or pip. JS tooling and
pyright come from npm.

```sh
uv sync                      # Python env (.venv), package installed editable
uv run matrilysin --help     # the tools
npm ci                       # tsc, eslint, pyright
npm test                     # unittest + node --test
npm run typecheck            # tsc + pyright (strict)
npm run lint                 # eslint + ruff
npm run check                # all of the above
npm run smoke                # smoke/: needs ffmpeg and ffprobe on PATH
npm run bench -- TRIAL OUT   # bench/cue-sweep/: about 30 min; see its --help
```

Runtime needs `ffmpeg` and `ffprobe`, which ship together, on PATH. That's
deliberate: the cutter stream-copies MP3 and M4A without re-encoding, which no
Python-native library does. PyAV is just FFmpeg's libraries in a wheel, so
turned down in favor of distro packages.

## Conventions

- **Tests first.** Write or change the test, see it fail, then the code.
- **Ask before adding a dependency**, runtime or dev.
- **Say so if there's a simpler way.** Treat a request as the goal, not the
  mechanism, and raise the alternative before writing code.
- **Formatting is automatic.** Code lines are wrapped at 120 columns, docstrings
  and comments are wrapped at 80, and ruff and eslint fail any over 90: module
  docstrings are --help text. Mechanical reformat commits go in
  `.git-blame-ignore-revs`.
- **Silence a type or lint finding only as a last resort:** prefer fixing it.
  If you must, suppress that one line, by rule name, with a reason.
- The fetcher will log structured JSON, one short object per line, with no
  secrets or file content (each log line should be under 1024 bytes).

## Commits

- Small and logically separate; unrelated cleanups get their own commit.
- Subject: an imperative sentence about behaviour, with no `scope:` prefix and
  no trailing period. Body: why, and what was measured, wrapped at 72.
- The agent commits; mjec reviews and pushes. Never push.
- This repo is public. Keep private infrastructure details (hostnames, other
  repos, feed keys) out of code, docs and commit messages.
