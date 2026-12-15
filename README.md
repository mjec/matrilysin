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
  roughly, and report where else it matches, in episodes you timed and ones
  you didn't. It can download a sample of a feed's episodes to find them in.

All four need [uv](https://docs.astral.sh/uv/) and `ffmpeg` (fetch also
`ffprobe`, which comes with it). Run them from the repository root:

```sh
uv run matrilysin fetch --workdir ~/shows --out /srv/feeds --base-url https://feeds.example/
uv run matrilysin trial --workdir ~/cue-trial
uv run matrilysin plot episode.mp3 cues/begin.wav cues/end.wav --quarters
uv run matrilysin cue eps/A.mp3@12:34 eps/B.mp3@3:02 --length 6 --dir eps -o cues/begin.wav
```

## Making a cue clip

1. Download a few episodes, picked at random from the feed's last year:

   ```sh
   uv run matrilysin cue --feed https://example.com/feed.rss --dir eps --sample 5
   ```

2. Listen to two or three of them, from different episodes, and note when the
   cue starts, to within a second, and about how long it runs.
3. Cut the clip, and check it against every episode in `eps`:

   ```sh
   uv run matrilysin cue eps/A.mp3@12:34 eps/B.mp3@3:02 eps/C.mp3@41:07 \
       --length 4 --dir eps -o cues/begin.wav
   ```

4. Read the report. Every time you gave should score 0.8 or more. Every match
   marked `*` is somewhere you didn't give: listen to each, as it is either a
   cue you didn't list or show audio the clip would cut. An episode with more or
   fewer matches than the rest is worth a listen too.

The clip is the stretch all your occurrences share, so a host talking over one
edge of one occurrence trims that edge from the clip, and each edge stops up to
0.1 s inside the shared audio, never past it: a cut made with it leaves a sliver
of bumper in rather than cut show.

Tried on six cues from two shows: with times within a second and a length at
least the cue's, five gave clips that found every cue the hand-cut clips did.
Four matched nothing else. The fifth is a bumper that is mostly quiet between
short loud hits: the quiet between hits need only agree loosely, so the clip runs
from hit to hit, but silence never counts, so a hit set off by silence is left
out. Its clip gave one or two other matches, each in an episode's first 30
seconds, which the planner ignores, or between two bumpers. Outside those times
and lengths, three runs gave a clip of about one hit, 1 to 1.6 s, that matched
in 24 to 28 places, most of them inside ad breaks: a short clip needs the
listen. Times off by more than `--slop` (2 s by default) can lock it onto
another recurring sound nearby, which the per-episode counts show.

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
directories and nothing else. A starting point, with a release installed at
`/opt/matrilysin/venv` (see below), or a checkout's `.venv` after `uv sync`:

```ini
# matrilysin-fetch.service
[Service]
Type=oneshot
User=matrilysin
ExecStart=/opt/matrilysin/venv/bin/matrilysin fetch \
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

See [SECURITY.md](SECURITY.md) for what fetch defends against, and what it
leaves to the deployment.

## Deploying from a release

Each [release](https://github.com/mjec/matrilysin/releases) has the wheel,
`requirements.txt` (the runtime dependencies `uv.lock` pins, with their hashes)
and `SHA256SUMS`. To install one, with uv and Python 3.11 or later on the host:

```sh
tag=v0.1.0   # or the latest:
# tag=$(curl -fsSL https://api.github.com/repos/mjec/matrilysin/releases/latest | jq -r .tag_name)
base=https://github.com/mjec/matrilysin/releases/download/$tag
dir=$(mktemp -d) && cd "$dir"
curl -fsSL -O "$base/SHA256SUMS" -O "$base/requirements.txt" -O "$base/matrilysin-${tag#v}-py3-none-any.whl"
sha256sum --check --ignore-missing SHA256SUMS
uv venv /opt/matrilysin/venv-$tag
uv pip install --python /opt/matrilysin/venv-$tag --require-hashes -r requirements.txt
uv pip install --python /opt/matrilysin/venv-$tag --no-deps matrilysin-${tag#v}-py3-none-any.whl
ln -sfn venv-$tag /opt/matrilysin/venv   # switch over; the old one stays to roll back to
```

`SHA256SUMS` comes from the same release as the files it checks, so it catches
a corrupt download, not a tampered release: that rests on GitHub and on who can
push tags here.

## Releasing

A tag `vX.Y.Z` on main, where `X.Y.Z` is `pyproject.toml`'s version, publishes
a release once CI passes on that commit (`.github/workflows/release.yaml`):

```sh
uv version --bump minor   # or patch, major; updates pyproject.toml and uv.lock
git commit -am "Release $(uv version --short)"
git tag -a "v$(uv version --short)" -m "v$(uv version --short)"
git push origin main "v$(uv version --short)"
```

A tag that doesn't match the version fails the release, and nothing is
published. To redo a failed one, delete the tag here and on GitHub, fix, and
tag again.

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
using Claude have that recorded in the `co-authored-by` trailer. This
represents my actual approach to working with Claude: as a pairing partner, with
co-authorship.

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

## The name

[Matrilysin](https://en.wikipedia.org/wiki/MMP7), also known as MMP-7, is a
protein that breaks down the extracellular matrix by cutting the peptide
bonds within other proteins. So it splits stuff up. It's one of the matrix
metalloproteinases, or MMPs, an initialism I wanted to use because this
project is a bit of a response to my inability to find success with a
different project.
