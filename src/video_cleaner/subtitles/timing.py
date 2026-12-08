"""Judging whether an aligned subtitle fits the film's speech.

ffsubsync always returns a best fit, even for another film's subtitle or one made for a
different cut, so its output is judged here against the speech data it was aligned to. There is
no search for a better timing: the cues are taken as they are. Two things are measured. The
correlation of the speech with the times a cue is shown must reach a minimum. Then the film is
cut into `PARTS` equal parts, and each part with enough cue time is asked which shift would fit
it best: that should be about none. A part without lines is accepted only if it has next to no
speech (a dialogue-free stretch, not a missing piece of the subtitle).

The module is pure (numpy only). The thresholds were measured on real films with this exact
arithmetic, so a change to a constant or to the arithmetic needs measuring again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

from video_cleaner.subtitles.textfmt import Cue

#: The rate of the speech data and of the cue track.
FRAMES_PER_S = 100

PARTS = 6
#: Parts that must have enough cue time to be judged at all.
MIN_READABLE_PARTS = 4
#: A part with less cue time than this, or shorter than `MIN_PART_LENGTH_S`, is empty.
MIN_PART_CUE_S = 5.0
MIN_PART_LENGTH_S = 2.0
#: An empty part with a smaller share of speech than this is a dialogue-free stretch.
QUIET_PART_SPEECH = 0.02
#: A cue counts for at most this long, so one endless cue cannot cover a film.
MAX_CUE_S = 10.0
#: How far each way a part is searched for its best shift (less in a short part).
SEARCH_S = 60.0
#: A part agrees when its best shift is no further than this.
AGREE_S = 1.0
#: A part that does not agree dissents when its best shift is this much stronger than any other
#: more than `PEAK_EXCLUSION_S` away; a weaker one says nothing either way.
DISSENT_RATIO = 1.2
PEAK_EXCLUSION_S = 3.0


@dataclass(frozen=True)
class TimingVerdict:
    """The outcome of `check_timing`.

    *reason* is safe to log (numbers only): the rule that failed, if one did, and always the
    numbers. *agreeing* and *dissenting* count readable parts; *readable* and *empty* add up to
    `PARTS`.
    """

    ok: bool
    reason: str
    correlation: float
    agreeing: int
    readable: int
    empty: int
    dissenting: int


def cue_track(cues: Sequence[Cue], frames: int) -> npt.NDArray[np.float64]:
    """*frames* values at `FRAMES_PER_S`: 1 while a cue is shown, 0 otherwise.

    Each cue counts for at most `MAX_CUE_S`, and what falls outside the film is dropped.
    """
    track = np.zeros(frames, dtype=np.float64)
    for cue in cues:
        end_ms = min(cue.end_ms, cue.start_ms + MAX_CUE_S * 1000)
        # Deliberately not ms / 10, which rounds some half frames the other way: this is the
        # expression the thresholds were measured with.
        start = max(round(cue.start_ms / 1000 * FRAMES_PER_S), 0)
        # Clipped at 0 too: a negative end would count from the end of the array.
        end = max(round(end_ms / 1000 * FRAMES_PER_S), 0)
        track[start:end] = 1.0
    return track


def _correlation(speech: npt.NDArray[np.float64], sub: npt.NDArray[np.float64]) -> float:
    """The Pearson correlation of the two tracks, 0 when either is constant."""
    if not speech.size:
        return 0.0
    x, y = speech - speech.mean(), sub - sub.mean()
    return float(np.sum(x * y) / (np.sqrt(np.sum(x * x) * np.sum(y * y)) or 1.0))


def _best_shift(
    speech: npt.NDArray[np.float64], sub: npt.NDArray[np.float64], limit_s: float
) -> tuple[float, float]:
    """The shift of *sub* within +/- *limit_s* that fits *speech* best, and its peak ratio.

    The shift is in seconds to add to *sub*. The ratio is that peak over the highest value more
    than `PEAK_EXCLUSION_S` away, infinite when there is no positive one.
    """
    x, y = speech - speech.mean(), sub - sub.mean()
    size = 1 << int(np.ceil(np.log2(2 * len(speech))))
    cc = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(y, size)), size)
    reach = int(limit_s * FRAMES_PER_S)
    window = np.concatenate([cc[-reach:], cc[: reach + 1]])
    k = int(np.argmax(window))
    rest = window.copy()
    margin = int(PEAK_EXCLUSION_S * FRAMES_PER_S)
    rest[max(k - margin, 0) : k + margin + 1] = -np.inf
    second = float(rest.max())
    ratio = float(window[k] / second) if second > 0 else float("inf")
    return (k - reach) / FRAMES_PER_S, ratio


def check_timing(
    speech: npt.NDArray[np.bool_],
    cues: Sequence[Cue],
    *,
    centre: bool,
    min_correlation: float,
) -> TimingVerdict:
    """Whether *cues* fit *speech* (`FRAMES_PER_S` values, true where someone is speaking).

    Accepted only if the correlation is at least *min_correlation*, every empty part is quiet,
    at least `MIN_READABLE_PARTS` parts are readable, none dissents and the readable ones agree:
    all of them, or all but one when the speech is from the *centre* channel (a downmix, with
    music and effects in it, is held to the stricter rule).
    """
    heard = speech.astype(np.float64)
    sub = cue_track(cues, len(heard))
    correlation = _correlation(heard, sub)

    shifts: dict[int, tuple[float, float]] = {}  # readable part number: (shift, peak ratio)
    unlined: list[int] = []  # empty parts that have speech
    edges = np.linspace(0, len(heard), PARTS + 1).astype(int)
    for number, (start, end) in enumerate(pairwise(edges), start=1):
        too_short = end - start < MIN_PART_LENGTH_S * FRAMES_PER_S
        if too_short or sub[start:end].sum() < MIN_PART_CUE_S * FRAMES_PER_S:
            if end > start and heard[start:end].mean() >= QUIET_PART_SPEECH:
                unlined.append(number)
            continue
        limit_s = min(SEARCH_S, (end - start) / (2 * FRAMES_PER_S))
        shifts[number] = _best_shift(heard[start:end], sub[start:end], limit_s)

    readable = len(shifts)
    empty = PARTS - readable
    agreeing = sum(abs(shift) <= AGREE_S for shift, _ in shifts.values())
    dissenting = [
        (number, shift)
        for number, (shift, ratio) in shifts.items()
        if abs(shift) > AGREE_S and ratio >= DISSENT_RATIO
    ]

    failed = ""
    if correlation < min_correlation:
        failed = f"correlation is below the minimum {min_correlation:g}"
    elif unlined:
        failed = f"part {unlined[0]} of {PARTS} has speech but no subtitle lines"
    elif readable < MIN_READABLE_PARTS:
        failed = f"only {readable} of {PARTS} parts have enough subtitle lines"
    elif dissenting:
        number, shift = dissenting[0]
        failed = f"part {number} of {PARTS} is {abs(shift):.1f} s off"
    elif agreeing < readable - (1 if centre else 0):
        failed = f"only {agreeing} of {readable} readable parts agree"

    numbers = (
        f"correlation {correlation:.2f}, {agreeing} of {readable} parts agreeing, "
        f"{empty} empty, {len(dissenting)} dissenting, {'centre channel' if centre else 'downmix'}"
    )
    return TimingVerdict(
        ok=not failed,
        reason=f"{failed}; {numbers}" if failed else numbers,
        correlation=correlation,
        agreeing=agreeing,
        readable=readable,
        empty=empty,
        dissenting=len(dissenting),
    )
