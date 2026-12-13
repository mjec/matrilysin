# AGENTS.md

Guidance for coding agents (and people) working in this repo.

## What this is

matrilysin cuts podcast ad breaks that are bounded by recurring cue sounds
(bumpers), by normalised cross-correlation against short cue clips. No speech
recognition, no LLM. See README.md for the tools and HANDOVER.md, if it still
exists, for history and open decisions.

**The one rule that decides everything:** a missed ad is fine; cut content is
not. Every ambiguity resolves to leaving audio in. A change that cuts more
needs evidence it never cuts show content.

`cue_trial.py`'s docstring is the spec for the cut planner. Read it before
changing how cuts are planned, and keep it in step with the code.

## Layout

- `cue_trial.py`: the do-nothing trial script, holding the matcher and the cut
  planner.
- `cue_plot.py`: writes the interactive score-vs-time page. It inlines
  `cue_plot.js` into the HTML as-is, so there is no JS build: types live in
  JSDoc and `tsc` only checks (`noEmit`). Don't convert it to `.ts` without
  deciding on a build step first.
- `tests/`: stdlib `unittest` for Python, and `node --test` for the JS.
  `test_cue_plot_js.py` runs the JS tests from unittest, and skips them if
  Node is missing.

## Commands

Python goes through uv, never a global interpreter or pip. JS tooling and
pyright come from npm.

```sh
uv sync                      # Python env (.venv)
npm ci                       # tsc, eslint, pyright
npm test                     # unittest + node --test
npm run typecheck            # tsc + pyright (strict)
npm run lint                 # eslint + ruff
npm run check                # all of the above
```

Runtime needs `ffmpeg` on PATH. That's deliberate: the cutter stream-copies
MP3 and M4A without re-encoding, which no Python-native library does. PyAV
(FFmpeg's libraries in a wheel) was considered and turned down, because
deployment installs ffmpeg anyway (`apk add ffmpeg`).

## Conventions

- **Tests first.** Write or change the test, see it fail, then the code.
- **Ask before adding a dependency**, runtime or dev. Approved: numpy, scipy;
  dev: ruff, pyright, typescript, eslint, @eslint/js, typescript-eslint,
  globals.
- **Say so if there's a simpler way.** Treat a request as the goal, not the
  mechanism, and raise the alternative before writing code.
- **Never commit audio.** Episodes and cue clips are copyrighted;
  `.gitignore` excludes audio, and trial workdirs live outside the repo.
- **Line endings are LF** (`.gitattributes` enforces it), and lines are at
  most 120 columns.
- **Silence a type or lint finding only as a last resort:** prefer fixing it.
  If you must, suppress that one line, by rule name, with a reason.
- The fetcher will log structured JSON, one short object per line, with no
  secrets or file content (syslog on Alpine truncates at about 1 KB).

## Commits

- Small and logically separate; unrelated cleanups get their own commit.
- Subject: an imperative sentence about behaviour, with no `scope:` prefix and
  no trailing period. Body: why, and what was measured, wrapped at 72.
- The agent commits; mjec reviews and pushes. Never push.
- This repo is public. Keep private infrastructure details (hostnames, the
  private Ansible repo, feed keys) out of code, docs and commit messages.
