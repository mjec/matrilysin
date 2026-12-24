# Security

matrilysin is built for one person's home use, at low stakes (see README.md).
This says where its trust boundaries are, what guards each, and what is left
to whoever deploys it.

To report a vulnerability, use "Report a vulnerability" on the repository's
Security tab, so it isn't public before there's a fix.

## Who controls what

| Input | Trusted? | Who controls it |
|---|---|---|
| `config.toml`, cue and ad clips, command-line arguments | yes | the operator |
| the work directory, including `state.json` | yes | fetch, run as the operator's user |
| feed XML | **no** | the feed's publisher, or anyone who compromises it or its host |
| enclosure URLs and their redirects | **no** | the same, plus any ad-insertion service in the chain |
| downloaded audio | **no** | the same |
| cover art, and its URL and redirects | **no** | the same; fetched only for a show with `feed_overlay` |
| a `dir` show's files and their names | **no** | whatever puts them there: handled as downloaded audio, and a name only ever escaped into XML |

Everything below is about the untrusted rows: a hostile feed is the threat.
fetch handles it unattended, and `trial` and `cue --feed` download from it too.

## The boundaries

**Network** (`net.py`). Episodes are fetched over http or https only, and
redirects to any other scheme are refused. A download stops at a size cap
(1 GiB by default) and a deadline (30 minutes), and lands in a `.part` file
that is renamed only once complete, so a failed one leaves nothing. The feed URL
itself comes from `config.toml` and isn't scheme-checked: it's trusted.

**Feed XML** (`feed.py`). Feeds over 32 MiB are refused before parsing. A feed
that declares an internal DTD subset, where entities would be declared, is
refused, which shuts out entity expansion ("billion laughs"). `fetch
--self-test` fails on an Expat older than 2.6.0, which is open to large-token
attacks.

**ffmpeg** (`audio.py`). This is the largest attack surface: ffmpeg parses
audio anyone can craft. It always runs from an argument list, never a shell.
fetch first has ffprobe check a file is audio in an episode format, then reads
it with `-protocol_whitelist file` and `-format_whitelist` limited to those
formats (mp3, mov/mp4/m4a, aac, ogg), so a crafted file can't make ffmpeg
open URLs or other demuxers. `cue`, `repeats` and `trial` (decode, cut and
snippets) use the same whitelist.

**Cover art** (`cover.py`). ffmpeg parses this too, if a show has an overlay.
It's downloaded as an episode is, up to 20 MiB, with a minute's deadline and a
minute's wait for each read, at most once a day. It's read with the same
protocol whitelist, only as PNG or JPEG, of at most 25 million pixels, and
ffmpeg never decodes past 36 million, so a small file can't claim a huge image.
What's served is a new JPEG, never upstream's bytes.

**Files** (`feed.py`, `fetch.py`). Every file name built from feed data is a
date, a slug of only `a-z0-9-`, a hash of the guid, and an extension from a
fixed list, so a feed can't choose a path. Writes are atomic: to `.part`, then
renamed.

**What's served.** The rewritten `feed.xml` keeps upstream's markup, titles and
descriptions included, so it can carry a script. It's safe to serve only with
the headers in [Serving `--out`](#serving---out), from a host name of its own.

**Releases** (`.github/workflows/`). Actions are pinned by commit SHA.
Workflows get read-only tokens, except the release job, which can write
releases and nothing else, and no checkout leaves its token in `.git/config` for
later steps, such as the build backend, to read. A release's `requirements.txt` pins every runtime
dependency with its hash. `SHA256SUMS` comes from the same release, so it
catches a corrupt download, not a tampered release: authenticity rests on
GitHub, and on who can push tags.

## What the deployment must do

- Serve `--out` with the `Content-Type`, `Content-Security-Policy` and
  `X-Content-Type-Options` headers [below](#serving---out), from its own host
  name.
- Run fetch as its own user, with write access to its work directory and
  `--out` only: there's a [systemd unit below](#running-fetch). Nothing else
  should be able to write the work directory, as `state.json` is trusted.
- Keep ffmpeg patched, and run `matrilysin fetch --self-test` after upgrading
  it, or Python.
- Keep Python patched too, for its Expat. A uv-managed Python carries its own,
  which the system's package manager never updates: only a newer Python, in a
  new venv, does.
- Limit fetch's outbound network if the host can reach anything private (see
  below).
- Keep credentials out of feed URLs, or keep fetch's logs private: errors can
  include URLs.
- `--base-url` may hold a secret path prefix, to keep what's served private.
  fetch never logs it, but writes it into every `feed.xml`, and the web
  server's access logs and podcast apps will hold it, as they would a query
  key.
- Run one fetch at a time: fetch has no lock of its own.

### Serving `--out`

On every file:

```nginx
location / {
    root /srv/feeds;
    types {
        application/rss+xml xml;
        audio/mpeg mp3;
        audio/mp4 m4a mp4;
        audio/aac aac;
        audio/ogg ogg oga opus;
        image/jpeg jpg;
    }
    add_header Content-Security-Policy "default-src 'none'; sandbox" always;
    add_header X-Content-Type-Options nosniff always;
}
```

Checked in Chromium: an XHTML `<script>` in a feed served as `application/xml`
ran; served as `application/rss+xml`, or with the policy above, it didn't.
Nothing here needs scripts, so the policy costs nothing.

### Running fetch

A starting point, with a release installed at `/opt/matrilysin/venv`:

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

## Known gaps

- **No SSRF filtering.** A feed's enclosure and cover URLs, and their redirects,
  can point at loopback or private addresses, and fetch will request them. The
  response is only ever treated as audio, or an image, but the request is made.
  Firewall fetch's egress if that matters where it runs.
- **`state.json` isn't validated.** fetch deletes the file it names when it
  prunes an episode. Only fetch should write it.
- **Cutting has no time limit.** Decoding and probing do, but ffmpeg's
  stream-copy for a cut does not.
- **Disk use is capped per episode only.** Nothing caps the total: watch the
  work directory and `--out`.
