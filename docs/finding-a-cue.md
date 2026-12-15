# Finding a cue for a new show

From a feed URL to cue clips in `config.toml`, with `matrilysin cue`. About
half an hour, most of it listening.

You need uv and ffmpeg, and a checkout of matrilysin (or an installed
release: drop the `uv run`).

## 1. Download a sample

```console
$ uv run matrilysin cue --feed https://example.com/show.rss --dir ~/cues/example-show --sample 5
fetching https://example.com/show.rss
downloading 2026-12-08 Episode 212: ...
...
5 episodes in /home/you/cues/example-show:
  /home/you/cues/example-show/2026-12-08-episode-212-3f1a9c2e.mp3
  ...
Listen for the cue in two or more, from different episodes if you can, and note when it
starts and about how long it runs. Then, with those times:
  uv run matrilysin cue EPISODE@M:SS EPISODE@M:SS --length SECONDS --dir /home/you/cues/example-show
$ 
```

The five are picked at random from the feed's last year, so you test the clip
against months of the show, not one week's mastering. The pick is saved as
`selection.json` in the directory: run it again and it reuses the same
episodes, downloading only what's missing. Delete that file to pick again.

- `--exclude "best of|rerun"` skips episodes by title: reruns often have
  older bumpers.
- `--seed 1` makes the pick repeatable across machines.

## 2. Listen

Open two or three of the episodes in anything that shows the time. For each
kind of cue you want (head, begin, end, bumper, tail: see `matrilysin trial
--help`), note:

- **when it starts**, to within a second. If unsure, say a little _early_:
  `cue` copes with early far better than late, especially for short cues.
- **about how long it runs**. If unsure, say a little _long_.

Pick occurrences from different episodes where you can.

## 3. Cut the clip

```sh
cd ~/cues/example-show && \
uv run matrilysin cue \
    2026-12-08-episode-212-3f1a9c2e.mp3@14:02 \
    2026-09-30-episode-201-9b0c11d4.mp3@22:47 \
    2026-05-12-episode-180-77aa0e51.mp3@9:15 \
    --length 4 --dir . -o begin.wav
```

It decodes every episode in `--dir`, lines your three occurrences up, keeps the
stretch they all share, and writes it to `begin.wav`. Then it matches the clip
against all five episodes and reports. See [Reading cue's report](reading-cues-report.md).

## 4. Check it, then use it

When the report is clean, meaning every time you gave scores 0.8 or more and
every starred match is a real cue you just didn't list:

1. Copy the clip next to `config.toml`, as, say, `cues/example-show-begin.wav`.
2. Add the show (see [config.toml](config.md) for every setting):

   ```toml
   [shows.example-show]
   feed = "https://example.com/show.rss"
   begin = "cues/example-show-begin.wav"
   end = "cues/example-show-end.wav"
   max_break = 300
   ```

3. Run `matrilysin trial --show example-show` and listen to its cuts before
   letting `fetch` loose on the feed.

## If it won't make a clip

| It says                                                                 | Try                                                                                                                                                                                                                                         |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `the cue at A is not at B (best score 0.2)`                             | B's time is wrong, or B has a different cue. Re-check B, or drop it.                                                                                                                                                                        |
| `the occurrences line up, but agree for 0.3 s at most`                  | The occurrences differ almost all the way through, or the cue is short sounds separated by silence (quiet that differs a little is bridged, silence isn't). Check the times, or clip it by hand: `matrilysin plot EPISODE CLIP --quarters`. |
| `note: what the occurrences share runs back to the start of the window` | The shared audio starts earlier than you said. Check it's the cue you meant, or add `--slop 4`.                                                                                                                                             |
| `note: the clip runs to the end of the window`                          | The cue is longer than `--length`: add more.                                                                                                                                                                                                |
