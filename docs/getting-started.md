# Getting started

From nothing to a show's ad-free feed.

## What you need

- [uv](https://docs.astral.sh/uv/), which brings Python 3.12 or later;
- `ffmpeg` and `ffprobe` on PATH, which ship together.

From a checkout, `uv sync` installs the `matrilysin` command into `.venv`. Run
it as `uv run matrilysin ...` from the repository root.

Alternatively you can run [a release](https://github.com/mjec/matrilysin/releases).

## The commands

| Command            | For                                                                                                                                              |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `matrilysin cue`   | Cutting a cue clip from a few rough times you heard it, and checking it against every episode.                                                   |
| `matrilysin repeats` | Finding audio that plays more than once across episodes, and clipping each, to pick a show's ads out of. |
| `matrilysin plot`  | Seeing a clip's match score against time across one episode, as an interactive page, to check or trim a clip by eye.                             |
| `matrilysin trial` | Trying a show's clips on a sample of episodes, cutting them, and walking you through listening to each cut. Changes nothing outside its workdir. |
| `matrilysin fetch` | The unattended part: one pass over every show's feed, cutting new episodes and writing a feed that points at them. Run it on a timer.            |

Each has `--help`.

```sh
uv run matrilysin cue --feed https://example.com/feed.rss --dir eps --sample 5
uv run matrilysin cue eps/A.mp3@12:34 eps/B.mp3@3:02 --length 6 --dir eps -o cues/begin.wav
uv run matrilysin repeats --dir eps -o repeats
uv run matrilysin plot episode.mp3 cues/begin.wav cues/end.wav --quarters
uv run matrilysin trial --workdir ~/cue-trial
uv run matrilysin fetch --workdir ~/shows --out /srv/feeds --base-url https://feeds.example/
```

## Adding a show

1. **Find its cues.** Listen to a few episodes for the sounds that mark the ad
   breaks every time: a head before the show starts, a begin and an end around
   each mid-roll break, maybe a bumper, a tail before the post-roll. Not every
   show has all of them. A show that repeats the same ads can be given
   the ads themselves instead: see [Finding a show's ads](finding-ads.md). One
   with neither can't be done.
2. **Cut a clip for each** with `matrilysin cue`: see
   [Finding a cue for a new show](finding-a-cue.md) and [Reading cue's report](reading-cues-report.md).
3. **Add the show to the workdir's [`config.toml`](config.md),** with its feed
   and its clips.
   Run `matrilysin trial --workdir DIR` once with no config there, and it
   writes a commented example to start from.
4. **Trial it.** `matrilysin trial --workdir DIR --show NAME` cuts a sample
   and walks you through each cut. Listen to them all, especially near the
   edges.
5. **Let fetch have it.** Add the show and its clips to the `config.toml` in
   fetch's `--workdir`. The next pass picks the show up.
