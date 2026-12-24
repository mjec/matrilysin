# matrilysin

<img src="docs/logo.png" alt="The structure of matrilysin: a purple ribbon around two amber zinc ions and two green calcium ions" width="240">

Cut podcast ad breaks that are bounded by recurring cue sounds (bumpers).

A podcast that marks its ad breaks with the same short sound every episode can
have them found by cross-correlation and cut without re-encoding. No speech
recognition or language model is involved, and ads without cues stay in.

**The one rule:** a missed ad is fine; cut content is not. Wherever matrilysin
is unsure, it leaves the audio in.

## How it works

1. **Cue clips.** For each show, you cut a short clip of each sound that marks
   its breaks: a head before the show, a begin and an end around each mid-roll,
   a bumper that does both, or a tail before the post-roll.
2. **Matching.** Each episode is decoded to 8 kHz mono, and every clip is slid
   along it by normalised cross-correlation. A score of 0.8 or more is a match,
   even if the episode's waveform is upside down (inverted polarity), which
   sounds the same. A host often talks over a cue's edge, so the quarter of a
   clip away from the show is matched too, and can complete a break whose other
   cue is clear.
3. **Planning.** Matches become cuts only when they make sense together: a
   begin followed by an end, within a show's maximum break length. Anything
   that doesn't fit is left in and noted. The spec is the docstring of
   [`plan.py`](src/matrilysin/plan.py).
   A show with no cues but the same ads each time can be given the ads
   themselves, which are cut wherever they play.
4. **Cutting.** ffmpeg stream-copies the kept stretches, so the audio isn't
   re-encoded.

## Commands

- `matrilysin cue`: cut a cue clip from a few times you heard the cue, and
  check where else it matches. It can download a sample of a feed to listen to.
- `matrilysin repeats`: find audio that plays more than once across a show's
  episodes, and clip each, to pick its ads out of.
- `matrilysin plot`: one episode's match scores against time, as an
  interactive page, for checking or trimming a clip by eye.
- `matrilysin trial`: try a show's clips on a sample of episodes, and walk
  through listening to each cut.
- `matrilysin fetch`: one unattended pass over every show's feed (or a
  directory of its audio files). It cuts new episodes, and serves them and a
  rewritten feed as static files. Run it on a timer.

They need [uv](https://docs.astral.sh/uv/), `ffmpeg` and `ffprobe`. ffmpeg is a
deliberate dependency: it's what stream-copies MP3 and M4A without
re-encoding.

**How to use them is in [docs/](docs/README.md):** getting started, the
[config file](docs/config.md), finding a show's cues, releasing and deploying.
Each command also has `--help`.

## Security

fetch reads feeds and audio that other people control, and serves what it
makes. [SECURITY.md](SECURITY.md) says where the boundaries are, and what a
deployment must do, including the headers to serve its output with.

## Development

```sh
uv sync
npm ci
npm run check   # types, lint and tests
npm run smoke   # against a real ffmpeg
```

[AGENTS.md](AGENTS.md) describes the layout, the conventions, and the benchmark
to run before changing how cue clips are found.

## AI Usage

Code was produced with significant input from Claude Code Opus 5.5. Commits made
using Claude have that recorded in the `co-authored-by` trailer. This
represents my actual approach to working with Claude: as a pairing partner, with
co-authorship.

This project is designed for home use by me with very low stakes, and the coding
standards reflect that.

## License and copyright

As this code was produced with AI, I **expressly do not warrant** that copyright
in the code is owned by named contributors to this repository. To the extent
that copyright is owned by named contributors, those works are licensed under
GPL v3.0 or later, as described in [LICENSE](LICENSE).

If part or all of this code is intellectual property owned by a person not a
named contributor to this repository, responsibility for infringement falls to
the person making a copy of or otherwise using this repository. Do so at your
own risk.

The [logo](src/matrilysin/matrilysin.png), and its
[smaller copy](docs/logo.png), is mjec's own render, and is licensed under GPL
v3.0 or later too. It was made with
[Protein Imager](https://3dproteinimaging.com/protein-imager), whose
[terms](https://3dproteinimaging.com/terms-conditions) leave the copyright in a
render with whoever makes it:

> Tomasello G, Armenia I, Molla G. The Protein Imager: a full-featured online
> molecular viewer interface with server-side HQ-rendering capabilities.
> *Bioinformatics* 2020; 36(9): 2909-2911.
> [doi:10.1093/bioinformatics/btaa009](https://doi.org/10.1093/bioinformatics/btaa009)

The structure is PDB entry [1MMP](https://doi.org/10.2210/pdb1MMP/pdb), matrilysin
with an inhibitor bound. PDB data is
[public domain (CC0)](https://www.rcsb.org/pages/policies), and this one is from:

> Browner MF, Smith WW, Castelhano AL. Matrilysin-inhibitor complexes: common
> themes among metalloproteases. *Biochemistry* 1995; 34: 6602-6610.
> [doi:10.1021/bi00020a004](https://doi.org/10.1021/bi00020a004)

## The name

[Matrilysin](https://en.wikipedia.org/wiki/MMP7) is a protein that breaks down
the extracellular matrix by cutting the peptide bonds within other proteins. So
it splits stuff up. It's one of the matrix metalloproteinases, or MMPs, an
initialism I wanted to use because this project is a bit of a response to my
inability to find success with a different project.
