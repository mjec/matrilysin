# Finding a show's ads

For a show that plays the same ads again and again, but has no sound that marks
its breaks. `matrilysin repeats` finds what plays more than once, you pick out
the ads, and [`ads`](config.md#whole-ads) cuts them.

## 1. Get some episodes

```console
$ uv run matrilysin cue --feed https://example.com/show.rss --dir eps --sample 20
```

An ad is found only if it plays at least twice in them, so more episodes find
more. Ones published close together, or downloaded at the same time, are
likelier to share ads.

## 2. Find what repeats

```console
$ uv run matrilysin repeats --dir eps -o repeats
looking for repeats in 5 episodes
episode-0814@17-21-19s.wav: 18.6 s, 4 places in 4 episodes
  episode-0720.mp3: 17:24.30 0.98
  episode-0733.mp3: 17:05.15 0.97
  episode-0751.mp3: 17:27.50 0.97
  episode-0814.mp3: 17:21.16 1.00
...
wrote 8 clips to repeats. Listen to each: a repeat may be show, not an ad
```

Each clip is named for the episode it was cut from, when it starts there, and
its length. Under it is where it plays, with its score there. The
list can miss a place, such as one inside a longer repeat; `trial` shows them all. Expect about
a minute for five to ten hour-long episodes. The time grows faster than the
number of episodes, as each is compared with every other.

`no match` means that copy sounds alike, but the clip wouldn't cut it: it's a
different version, or plays at a slightly different speed.

## 3. Pick out the ads

**Listen to every clip, from start to end.** Theme music, stings, credits and
"we'll be right back" repeat too, and nothing in the output tells them from ads.
Whatever you put in `ads` is cut wherever it plays.

- All ad: move it to the show's `ads` directory.
- Part ad, part show: trim it to the ad first.
- Two ads that always play together are one clip, which is fine to keep. Once an
  episode has them apart, there are clips of each too. Keep those as well: where
  they overlap, they make one cut.

A clip stops up to 0.1 s inside the ad at each end, so a sliver of ad may be
left in.

Repeats under `--min-length` (5 s) get no clip. Those over `--max-length`
(120 s) are listed, not clipped: they may be a rerun, or a whole break that never
changes. Raise it to get them.

## 4. Try them

Add the directory to the show in [`config.toml`](config.md#whole-ads), then run
`matrilysin trial` and listen to each cut. Do this before `fetch` first runs for
the show: it cuts each episode only once.

As ads change, run `repeats` again on newer episodes, with a new `-o`.
