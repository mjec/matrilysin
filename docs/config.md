# config.toml

One file says which shows to cut, with which cue clips, and how. `trial` and
`fetch` read it from their `--workdir`. Cue clip paths are relative to it.

## A file to start from

Copy this into `config.toml` in your workdir, or run `matrilysin trial
--workdir DIR` once with no config there and it writes this for you. Replace
the show with yours.

```toml
# Settings every show shares unless it sets its own: any show setting but its
# feed or dir, cue clips, ads and feed_image.
[defaults]
# thresh = 0.8              # minimum similarity for a cue match
# rescue_thresh = 0.8       # for the show-distant quarter of a begin/end that completes a break
# clear_zone = 30           # seconds after the head and before the tail with no begin/end
# min_gap = 30              # shortest break, and the space every begin/end bumper needs
# merge_gap = 5             # matches closer than this are one bumper; under min_gap
# episodes = 5              # trial: how many to sample
# keep = 10                 # fetch: serve the newest 10 (default: all)
# start = 3                 # fetch: how many to cut on the first run (default: keep, or 3)
# exclude = "best of|trailer"  # skip episodes whose title matches (regex, any case)
# feed_title = "%s via matrilysin"  # fetch: the served feed's title; %s is the original
# feed_author = "%s via matrilysin" # fetch: its author, likewise
# feed_overlay = "matrilysin" # fetch: goes in its cover's corner: our logo, or an image's path

# The fetcher's limits. An episode past either size is rejected, unless it's
# only too long to cut, when it's served uncut. A download past its time is
# tried again next run.
[fetch]
# max_episode_hours = 6
# max_episode_mb = 1024
# download_minutes = 30

# One table per show, [shows.NAME]. Paths are relative to this file. Each cue
# is optional, but begin and end go together, and each cue needs its limit
# (seconds, with slack). A show whose breaks open and close with the same sting
# has one clip for both, bumper = "cues/show-bumper.wav" (with max_break), and
# needs begin or end only for a break that opens or closes differently.
# max_tail without a tail clip lets a break still open at the end run to the
# end of the file.
# For ads with no cue around them: ads = "cues/show-ads" is a directory of
# clips, each a whole ad, cut wherever all of it plays. It needs no limit.
[shows.money-stuff]
feed = "https://example.com/feed.rss"  # or dir = "inbox/money-stuff": its audio files
head = "cues/money-stuff-head.wav"    # pre-roll: start of file to this cue
max_head = 180
begin = "cues/money-stuff-begin.wav"  # mid-roll: begin cue to end cue
end = "cues/money-stuff-end.wav"
max_break = 400
tail = "cues/money-stuff-tail.wav"    # post-roll: this cue to end of file
max_tail = 240
```

## Layout

Three tables, and nothing else:

- `[shows.NAME]`: one per show. NAME becomes a directory name, so it's
  letters, digits, `-` and `_`, starting with a letter or digit.
- `[defaults]`: settings every show shares unless it sets its own. It can hold
  any show setting except `feed`, `dir`, the cue clips and `feed_image`.
- `[fetch]`: limits on what `fetch` will download and cut.

A file with no shows is valid, and does nothing. An unknown table or key is an
error, naming where it is, rather than ignored.

## A show (`[show.example-show-name]`)

| Setting     | Default   | Meaning                                                                                                    |
| ----------- | --------- | ---------------------------------------------------------------------------------------------------------- |
| `feed`      | or `dir`  | The show's RSS feed URL, http or https. A show has `feed` or `dir`, not both.                              |
| `dir`       | or `feed` | In place of a feed, a directory of the show's audio files, relative to this file: see below.               |
| `head`      | none      | Pre-roll cue: cut from the start of the file to the end of the first head match.                           |
| `begin`     | none      | Mid-roll cue that opens a break: cut from it to the next end cue.                                          |
| `end`       | none      | Mid-roll cue that closes a break.                                                                          |
| `bumper`    | none      | Mid-roll cue that both opens and closes breaks, for shows whose breaks open and close with the same sting. |
| `tail`      | none      | Post-roll cue: cut from the start of the tail match to the end of the file.                                |
| `ads`       | none      | A directory of clips, each a whole ad: cut wherever all of it plays. See below.                            |
| `max_head`  | none      | Longest head cut, in seconds. Required with `head`.                                                        |
| `max_break` | none      | Longest mid-roll break, in seconds. Required with `begin`, `end` or `bumper`.                              |
| `max_tail`  | none      | Longest tail cut, in seconds. Required with `tail`.                                                        |

Cue clips are audio files, usually short WAVs cut with `matrilysin cue`: see
[Finding a cue for a new show](finding-a-cue.md). A show needs at
least one, or `ads`. `begin` and `end` go together, unless there's a `bumper`: then
either can be added for a break that opens or closes differently.

Set the limits with slack: a break longer than its limit is left in, and
noted. `max_tail` without a `tail` clip lets a break still open at the end of
the file run to the end.

### Whole ads

For a show that plays the same ads again and again, but has no sound that marks
its breaks, `ads` is a directory of the ads themselves:

```toml
[shows.example-show]
feed = "https://example.com/show.rss"
ads = "cues/example-show-ads"
```

`matrilysin repeats` finds them: see [Finding a show's ads](finding-ads.md).

Every audio file in it (WAV, FLAC, or what an episode can be) is one ad. Hidden
files, subdirectories and anything else are ignored. An ad is cut from its start
to its end wherever it plays, and nothing else is, so it needs no limit.
`thresh`, `min_gap` and `clear_zone` don't apply. It works alongside the cues.

- **All of the clip gets cut, so it must be all ad.** Trim it just inside the
  ad's edges. A clip under 3 seconds is an error: it's likelier a sting, which
  would go from the show too.
- All of it must match: a score of 0.8 or more overall, and every half second
  alike. So a shorter version of an ad, or one playing at a slightly different
  speed, is left in. Give each version a clip of its own.
- Two ads in a row need a clip each. A pause between them stays in.
- An empty or missing directory is an error, and `fetch` leaves the show's new
  episodes for a later run.
- `fetch` cuts each episode once, so a new clip counts only for episodes it
  hasn't yet served.
- Each clip adds a second or two for every hour of audio.

### Episodes from a directory

A show with `dir` takes its episodes from the audio files directly in that
directory (`.mp3`, `.m4a`, `.mp4`, `.aac`, `.ogg`, `.oga`, `.opus`), for a show
you get some other way than a feed. `fetch` cuts them and serves them in a
feed it makes, titled with the show's name, as it would a feed's. `trial` picks
its sample from them.

- Each file is one episode, known by its file name: renaming one makes it a new
  episode. Its title is the name without the extension, and its date is when
  the file last changed.
- Hidden files, subdirectories and files whose names hold control characters
  are ignored.
- A file changed in the last five minutes waits for a later run, in case it's
  still being written: a cut-off file would be served short. Write files
  elsewhere and move them in, or leave them be.
- Files are only read, never moved or deleted. A served episode stays served
  after its file goes, until `keep` prunes it.
- `start` counts from the first run that finds files there.

## Matching and planning

These can go in `[defaults]` or in a show. The planner's rules are the
docstring of [`plan.py`](../src/matrilysin/plan.py).

| Setting         | Default | Meaning                                                                                                                                                               |
| --------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `thresh`        | 0.8     | The similarity, above 0 and at most 1, a clip must reach to match.                                                                                                    |
| `rescue_thresh` | 0.8     | The similarity the quarter of a begin or end clip away from the show must reach to complete a break whose other cue matched. For cues the host talks over.            |
| `clear_zone`    | 30      | Seconds after the head cut and before the tail cut (or the file's start and end) where begin and end matches are ignored, for intros and outros that share the sting. |
| `min_gap`       | 30      | Seconds. A mid-roll match closer than this to another is dropped, and its audio left in: real ones are separated by a break or a show segment.                        |
| `merge_gap`     | 5       | Seconds. Mid-roll matches closer than this are one bumper. Must be under `min_gap`.                                                                                   |
| `exclude`       | none    | A regular expression, matched anywhere in an episode's title, ignoring case. `trial` and `fetch` skip episodes it matches, such as reruns with older bumpers.         |

## `trial` and `fetch`

These can go in `[defaults]` or in a show.

| Setting    | Default        | Meaning                                                                                                                              |
| ---------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `episodes` | 5              | `trial`: how many episodes to sample.                                                                                                |
| `keep`     | all            | `fetch`: serve the newest this many episodes, deleting older ones.                                                                   |
| `start`    | `keep`, else 3 | `fetch`: on a show's first run, cut only the newest this many, and record the rest as skipped. A whole number above 0, as is `keep`. |

`fetch` looks at each episode once. Changing `exclude` or `start` later neither
pulls in old episodes nor removes served ones.

## How the served feed looks

These make it clear in a podcast app which podcasts come through matrilysin.
They can go in `[defaults]` or in a show, but for `feed_image`, which is one
show's. Left out, the feed keeps upstream's.

| Setting        | Default    | Meaning                                                                                                     |
| -------------- | ---------- | ----------------------------------------------------------------------------------------------------------- |
| `feed_title`   | upstream's | `fetch`: the served feed's title. `%s` in it is the original.                                               |
| `feed_author`  | upstream's | `fetch`: the served feed's author. `%s` in it is the original.                                              |
| `feed_image`   | upstream's | `fetch`: a PNG or JPEG to serve as the cover, relative to this file.                                        |
| `feed_overlay` | `"none"`   | `fetch`: what goes in the cover's corner: `"matrilysin"`, our logo, or a PNG or JPEG relative to this file. |

`feed_title = "%s via matrilysin"` makes `Money Stuff` into `Money Stuff via
matrilysin`. Text without `%s` replaces the original. A show opts out of a
setting in `[defaults]` with `"%s"`.

- A feed with no author gets one only from text without `%s`.
- A `dir` show's original title is the show's name, and it has no author.
- Episodes keep their own titles and authors.
- A change takes effect on the next run.

### The cover

`feed_overlay = "matrilysin"` in `[defaults]` puts the logo on every show's
cover, at 40% of its size, on a white disc so it's seen whatever the cover's
colour:

|                   | no overlay         | an overlay                                |
| ----------------- | ------------------ | ----------------------------------------- |
| a feed's cover    | upstream's         | upstream's, with the overlay              |
| no cover (`dir`)  | none               | the overlay alone, full size, on white    |
| with `feed_image` | your image         | your image, with the overlay              |

- An overlay should be a PNG with a transparent background. Yours goes on no
  disc: draw one into it if you want one. A file called `none` or
  `matrilysin` needs a `./` in front.
- Apple Podcasts takes covers from 1400 to 3000 pixels square. A cover is
  scaled, keeping its shape, so its longer side is in that range, and served as
  a JPEG, with white where it was transparent. Make `feed_image` square.
- `fetch` downloads upstream's cover at most once a day, so a new one there can
  take that long to show. A download that fails waits a day too. It must be a
  PNG or JPEG, up to 20 MiB and 25 million pixels.
- If a cover can't be made, `fetch` logs `cover_failed`, and serves the last
  good one, or else upstream's. The episodes are served regardless.
- Episodes with art of their own keep it, so an app that shows it shows no
  overlay there.
- The web server must serve `.jpg` as `image/jpeg`: see
  [SECURITY.md](../SECURITY.md#serving---out).

## Fetch limits

These go in `[fetch]` and apply globally.

Limits on each episode, in the units people think in. Each must be above 0.

| Setting             | Default | Meaning                                                                                                      |
| ------------------- | ------- | ------------------------------------------------------------------------------------------------------------ |
| `max_episode_hours` | 6       | An episode longer than this isn't cut, and is served uncut.                                                  |
| `max_episode_mb`    | 1024    | An episode bigger than this, in MiB, is rejected, and not served at all.                                     |
| `download_minutes`  | 30      | A download that takes longer is abandoned and tried again next run. After a week of failures, it's rejected. |
