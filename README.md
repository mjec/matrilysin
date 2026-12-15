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
- `matrilysin cue`: cut a cue clip from a few times you heard the cue, given
  roughly, and report everywhere else the clip matches.

All four need [uv](https://docs.astral.sh/uv/) and `ffmpeg` (fetch also
`ffprobe`, which comes with it). Run them from the repository root:

```sh
uv run matrilysin fetch --workdir ~/shows --out /srv/feeds --base-url https://feeds.example/
uv run matrilysin trial --workdir ~/cue-trial
uv run matrilysin plot episode.mp3 cues/begin.wav cues/end.wav --quarters
uv run matrilysin cue ep1.mp3@12:34 ep1.mp3@45:10 ep2.mp3@3:02 --length 6 -o cues/begin.wav
```

## Deploying fetch

fetch handles files other people choose: the feed, and the audio it points
at. It refuses what isn't an episode, but two things are up to the deployment.

**Serve `--out` with these headers**, on every file:

```nginx
location / {
    root /srv/feeds;
    types {
        application/rss+xml xml;
        audio/mpeg mp3;
        audio/mp4 m4a mp4;
        audio/aac aac;
        audio/ogg ogg oga opus;
    }
    add_header Content-Security-Policy "default-src 'none'; sandbox" always;
    add_header X-Content-Type-Options nosniff always;
}
```

`feed.xml` keeps upstream's markup, so it can carry a script. Checked in
Chromium: an XHTML `<script>` in a feed served as `application/xml` ran; served
as `application/rss+xml`, or with the policy above, it didn't. Nothing here
needs scripts, so the policy costs nothing. Give `--out` its own host name, so
nothing else shares its origin.

**Run it as its own user, with systemd's sandboxing.** ffmpeg parses hostile
files, so keep it patched, and give the fetcher write access to its two
directories and nothing else. A starting point, with the repository at
`/opt/matrilysin` after `uv sync`:

```ini
# matrilysin-fetch.service
[Service]
Type=oneshot
User=matrilysin
ExecStart=/opt/matrilysin/.venv/bin/matrilysin fetch \
    --workdir /var/lib/matrilysin --out /srv/feeds \
    --base-url https://feeds.example/
ProtectSystem=strict
ReadWritePaths=/var/lib/matrilysin /srv/feeds
ProtectHome=yes
PrivateTmp=yes
NoNewPrivileges=yes

# matrilysin-fetch.timer
[Timer]
OnCalendar=hourly
[Install]
WantedBy=timers.target
```

Run `matrilysin fetch --self-test` with the same paths after installing or
upgrading ffmpeg. Logs are JSON, one line each, in the journal.

## Tests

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
