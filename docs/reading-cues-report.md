# Reading cue's report

`matrilysin cue` ends with a report. These are the patterns worth knowing,
found by running it against two real shows. The output below is illustrative:
names, times and scores are made up to show each pattern.

## A good one

```text
wrote begin.wav: 2.84 s from A.mp3@1:00, starting 1:01.44; its worst score at another time given is 1.00
at the times given (whole clip, first 1/4, last 1/4; a match scores 0.8 or more):
  A.mp3@1:00: 1.00, 1.00, 1.00
  B.mp3@0:46: 1.00, 1.00, 1.00
matches in each episode; * is at no time given: listen to each, it may be show audio the clip would cut
  A.mp3: 2 matches: 1:01.44 1.00, 3:21.84* 1.00
  B.mp3: 3 matches: 0:46.24 1.00, 2:31.14* 1.00, 3:51.14* 1.00
  C.mp3 (no time given): 2 matches: 12:03.10* 0.97, 31:40.88* 0.99
best score below 0.8 anywhere: 0.04
```

- **The first line** says which occurrence the clip was cut from and where.
  It's whichever agreed best with the others.
- **"at the times given"**: the whole clip's score, then its first and last
  quarters. matrilysin uses a clean quarter to rescue a cue the host talks
  over, so a high quarter score matters even where the whole is lower.
- **"matches in each episode"**: every match, starred where you gave no time.
  Listen to each starred one. Here they're the breaks you didn't list, which is
  what you want.
- **"best score below 0.8"** is the margin. Near 0 is good. Above about 0.6,
  something else in the show nearly matches.

The clip's start is often later than the time you gave, here 1:01.44 for
1:00. That's on purpose: if the host talks over the start of any occurrence,
that part isn't shared, so it's left out of the clip. Each edge also stops up
to 0.1 s inside the shared audio. A cut made with this clip leaves a sliver of
bumper in rather than cut show.

## Locked onto the wrong sound

```text
  A.mp3: 1 match: 2:07.10 0.99
  B.mp3: 1 match: 2:07.13 0.99
  C.mp3 (no time given): 2 matches: 2:07.40* 0.98, 1:00:31.40* 0.98
  D.mp3 (no time given): 0 matches
  E.mp3 (no time given): 2 matches: 2:02.20* 0.99, 50:26.60* 0.97
```

The times given all match, but the counts are uneven: D has none, and C and E
have one near the end that A and B don't. In testing this happened with every
time stated 2–3 s early and a short `--length`. The clip found theme music just
before the real cue, which also plays in some outros.

Fix it by re-checking the times, saying them a little later or giving a
longer `--length`, and running again. **Uneven counts across episodes are the
tell**, so check a few episodes with no time given (`--dir`).

## Sounds the same, but doesn't match

An episode can hold a cue that sounds identical and still score near 0, because
its music runs at a slightly different speed. In one show's 15 s intro it ran
0.1% slow in one episode, and even 1 s of it scored only about 0.5. But the
first 2 s, before the music took over, weren't off, and matched at 0.97. So
**try a shorter `--length`, from a different part of the cue.** A short cue is
likelier to recur, so check the starred matches.

Inverted polarity, where the waveform is upside down, isn't a problem: it's
ignored when matching, and when lining occurrences up.

## A talked-over cue

If the host usually talks over a cue, the clip comes out shorter than you'd
expect, because it's only the part every occurrence has clean. That's fine.
Expect some episodes to show a match a beat or two later than the others where
the cue repeats a phrase. matrilysin merges matches a few seconds apart into
one bumper.

## A sparse cue: quiet between short hits

Some bumpers are mostly quiet between a few short loud hits, and the quiet
carries different room tone or bed in each episode. `cue` handles these: the
clip must start and end on frames every occurrence agrees on, but the frames in
between need only agree loosely (0.4). So the clip runs from hit to hit.

Two things to expect:

- **Silence never counts**, so a hit set off from the rest by true silence is
  left out. The clip is shorter than the bumper; that's the safe side.
- **Check the starred matches.** In testing, a bumper's clip from good times
  and lengths had one or two other matches, in an episode's first 30 s (which
  the planner ignores) or between two bumpers. But a clip of about one hit,
  1–1.6 s, from a too-short `--length` or a time off by 2 s, matched in 24–28
  places. Most were inside ad breaks, but a clip that short needs the listen:
  try again with a longer `--length`.

## A cue it can't do

```text
matrilysin cue: the occurrences line up, but agree for 0.38 s at most, under --min-length 1.0 s; the best they agree anywhere is 1.00, against --thresh 0.8
```

"Line up" with a high "best" means it found the cue in every episode, but the
occurrences only agree for moments at a time, even loosely. That's audio that
differs between episodes all the way through, or short sounds with silence
between them. Check the times first. If they're right, cut that one by hand,
and check it with `matrilysin plot EPISODE CLIP --quarters`.

## Exit status

`cue` exits 1 if the clip scores under `--thresh` at any time you gave (marked
`MISSED`). It still writes the clip, so you can look at it.
