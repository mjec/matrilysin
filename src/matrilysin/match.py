"""Find cue clips in episode audio.

Matching is normalised cross-correlation (cosine similarity, 1.0 = the identical
waveform) on 8 kHz mono, so a quiet cue under a loud show still scores near 1.0
and loud speech does not. Its sign is ignored: some episodes are mastered with
their polarity inverted, which sounds the same. A cue scores thresh or more to
count on its own.
"""

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import signal

RATE = 8000
CHUNK_SECONDS = 600  # similarity() works through this much audio at a time
POOL_SAMPLES = RATE // 100  # find_cue looks for peaks among 10 ms block maxima
DEFAULT_THRESH = 0.8
# How much better than a plain match near it an inverted one must score to be
# taken instead. A tonal cue nearly matches its own inverse half a cycle away:
# on real audio, such ties were within 0.02, and moved cuts by up to 0.1 s.
INVERTED_HANDICAP = 0.05
# find_whole checks a clip in pieces this long. In real copies of ads, from
# different episodes, no piece scored under 0.86; audio that differs scores
# about 0.
PIECE_S = 0.5
PIECE_THRESH = 0.6
QUIET = 0.01  # a piece with under this much of the clip's mean energy is a pause

# Decoded audio: int16 from ffmpeg, but tests and plot pass floats too.
Audio = npt.NDArray[np.integer[Any] | np.floating[Any]]
# One normalised cross-correlation score per lag.
Scores = npt.NDArray[np.float32]


@dataclasses.dataclass(frozen=True)
class Match:
    start: float
    end: float
    score: float


def similarity(hay: Audio, needle: Audio, chunk: int = CHUNK_SECONDS * RATE) -> Scores:
    """How alike needle and every window of hay sound: correlation() less its
    sign, so 0 to 1, and 1.0 is the identical waveform or its inverse."""
    score = correlation(hay, needle, chunk)
    return np.abs(score, out=score)


def correlation(hay: Audio, needle: Audio, chunk: int = CHUNK_SECONDS * RATE) -> Scores:
    """Normalised cross-correlation of needle against every window of hay.

    Returns one float32 score per lag: index k is the cosine similarity of the cue
    starting at sample k (1.0 = the identical waveform, -1.0 = its inverse).
    Windows that are near silence score 0.

    Works through hay chunk lags at a time, so the float64 working arrays stay the
    size of one chunk however long the episode.
    """
    needle64 = np.asarray(needle, dtype=np.float64)
    n = needle64.size
    lags = hay.size - n + 1
    score = np.zeros(max(lags, 0), dtype=np.float32)
    needle_energy = float(np.dot(needle64, needle64))
    # Below this the window is near silence, and its score would be noise over noise.
    silence = needle_energy * 1e-4
    reversed_needle = needle64[::-1]
    for start in range(0, max(lags, 0), chunk):
        stop = min(start + chunk, lags)
        seg = np.asarray(hay[start : stop + n - 1], dtype=np.float64)
        corr = signal.oaconvolve(seg, reversed_needle, mode="valid")
        cum = np.concatenate(([0.0], np.cumsum(seg * seg)))
        window_energy = cum[n:] - cum[:-n]
        ok = window_energy > silence
        part = np.zeros(stop - start)
        part[ok] = corr[ok] / np.sqrt(needle_energy * window_energy[ok])
        score[start:stop] = part
    return score


def polarity_ranked(signed: Scores) -> Scores:
    """correlation()'s scores as they compare when choosing the best place for a
    cue: either polarity, an inverted one less INVERTED_HANDICAP."""
    return np.maximum(signed, -signed - INVERTED_HANDICAP)


def find_cue(hay: Audio, needle: Audio, rate: int, thresh: float) -> tuple[list[Match], float]:
    """Where needle occurs in hay, in either polarity, by similarity().
    Of matches within a cue-length the best is kept, an inverted one losing
    INVERTED_HANDICAP in that comparison only.

    Returns (matches, best_miss): matches score >= thresh; best_miss is the highest
    peak below thresh, which says how much margin the threshold has. Peaks are at
    least one cue-length apart, so a match's own shoulders don't count as misses.
    """
    n = needle.size
    # Peak-finding on every lag of a long episode needs gigabytes (find_peaks copies
    # to float64, and noise has a local maximum every few samples), so look for
    # peaks among block maxima instead; each keeps its exact lag.
    signed = correlation(hay, needle)
    ranks, positions = pool_max(polarity_ranked(signed), POOL_SAMPLES)
    values = np.abs(signed[positions])
    # find_peaks never takes an end point, so give both a lower neighbour: a cue
    # can start with the file, or end with it.
    padded, _ = signal.find_peaks(np.pad(ranks, 1, constant_values=-1), distance=max(1, n // POOL_SAMPLES))
    peaks = padded - 1
    matches = [
        Match(positions[k] / rate, (positions[k] + n) / rate, float(values[k])) for k in peaks if values[k] >= thresh
    ]
    misses = values[peaks][values[peaks] < thresh]
    return matches, float(misses.max()) if misses.size else 0.0


def find_whole(hay: Audio, needle: Audio, rate: int, thresh: float) -> tuple[list[Match], float]:
    """Where all of needle occurs in hay: find_cue's matches, less any with a
    piece that differs. As find_cue, returns (matches, best_miss), and a match
    refused is a miss.

    For a clip that is itself cut out, such as an ad. Its score is an average: a
    30 s ad's shorter version, then show, can score 0.8 against it.
    """
    matches, best_miss = find_cue(hay, needle, rate, thresh)
    whole: list[Match] = []
    for x in matches:
        at = round(x.start * rate)
        if every_piece_agrees(hay[at : at + needle.size], needle, max(1, round(needle.size / (PIECE_S * rate)))):
            whole.append(x)
        else:
            best_miss = max(best_miss, x.score)
    return whole, best_miss


def every_piece_agrees(a: Audio, b: Audio, pieces: int) -> bool:
    """Whether a and b, the same length, are the same audio in each of this many
    equal pieces: alike, in the polarity of the whole, or a pause in both."""
    a64, b64 = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    polarity = -1 if np.dot(a64, b64) < 0 else 1
    quiet_a, quiet_b = QUIET * float(np.mean(a64 * a64)), QUIET * float(np.mean(b64 * b64))
    for pa, pb in zip(np.array_split(a64, pieces), np.array_split(b64, pieces), strict=True):
        energy_a, energy_b = float(np.dot(pa, pa)), float(np.dot(pb, pb))
        if energy_a <= quiet_a * pa.size and energy_b <= quiet_b * pb.size:
            continue
        if polarity * float(np.dot(pa, pb)) < PIECE_THRESH * np.sqrt(energy_a * energy_b) or not energy_a * energy_b:
            return False
    return True


def pool_max(score: Scores, size: int) -> tuple[Scores, npt.NDArray[np.intp]]:
    """(values, positions): the maximum of each run of size scores, and its index
    in score. The last run may be short."""
    full = score.size // size * size
    blocks = score[:full].reshape(-1, size)
    # numpy < 2.5 types argmax(axis=...) as Any, which makes arange unknown.
    best: npt.NDArray[np.intp] = blocks.argmax(axis=1)
    values = blocks[np.arange(best.size), best]
    positions = best + np.arange(best.size) * size
    if full < score.size:
        j = int(score[full:].argmax())
        values = np.append(values, score[full + j])
        positions = np.append(positions, full + j)
    return values, positions


def far_quarter(kind: str, needle: Audio) -> tuple[Audio, int]:
    """The show-distant quarter of a begin or end clip, and its offset in samples.

    The host talks over the show-side edge of a bumper: the start of a begin cue,
    the end of an end cue. The other edge is the one that stays clean. A bumper
    clip has one of each: far_quarter("begin", ...) and far_quarter("end", ...).
    """
    q = needle.size // 4
    if kind == "begin":
        return needle[needle.size - q :], needle.size - q
    return needle[:q], 0
