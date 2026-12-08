"""Judging an aligned subtitle against speech data (synthetic films only)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from video_cleaner.subtitles.textfmt import Cue
from video_cleaner.subtitles.timing import TimingVerdict, check_timing, cue_track

Speech = npt.NDArray[np.bool_]


def film(seed: int = 7, seconds: int = 600) -> tuple[Speech, list[Cue]]:
    """Speech data with irregular dialogue, and the subtitle that fits it exactly."""
    rng = np.random.default_rng(seed)
    speech = np.zeros(seconds * 100, dtype=bool)
    cues: list[Cue] = []
    at = 2.0
    while at < seconds - 5:
        length = float(rng.uniform(1.0, 3.5))
        speech[int(at * 100) : int((at + length) * 100)] = True
        cues.append(Cue(int(at * 1000), int((at + length) * 1000), "line"))
        at += length + float(rng.uniform(0.5, 6.0))
    return speech, cues


def moved(cues: list[Cue], shift_s: float, after_s: float = 0.0) -> list[Cue]:
    ms = int(shift_s * 1000)
    return [
        Cue(c.start_ms + ms, c.end_ms + ms, c.text) if c.start_ms >= after_s * 1000 else c
        for c in cues
    ]


def check(speech: Speech, cues: list[Cue], centre: bool = True) -> TimingVerdict:
    return check_timing(speech, cues, centre=centre, min_correlation=0.25)


def test_the_right_timing_is_accepted_on_both_rules() -> None:
    speech, cues = film()
    for centre in (True, False):
        v = check(speech, cues, centre)
        assert v.ok and (v.agreeing, v.readable, v.empty, v.dissenting) == (6, 6, 0, 0)
        assert v.correlation > 0.9


@pytest.mark.parametrize(("centre", "source"), [(True, "centre channel"), (False, "downmix")])
def test_an_accepted_reason_carries_the_numbers(centre: bool, source: str) -> None:
    speech, cues = film()
    v = check(speech, cues, centre)
    assert v.reason == (
        f"correlation {v.correlation:.2f}, 6 of 6 parts agreeing, 0 empty, 0 dissenting, {source}"
    )


def test_a_shifted_subtitle_is_rejected_for_correlation() -> None:
    speech, cues = film()
    v = check(speech, moved(cues, 5.0))
    assert not v.ok and v.reason.startswith("correlation") and "below" in v.reason
    assert v.reason.endswith("dissenting, centre channel")


def test_another_films_subtitle_is_rejected() -> None:
    assert not check(film()[0], film(seed=8)[1]).ok


def test_a_different_cut_dissents() -> None:
    speech, cues = film()
    v = check(speech, moved(cues, 30.0, after_s=300))
    assert not v.ok and v.dissenting == 3 and v.correlation > 0.25
    assert v.reason.startswith("part 4 of 6 is 30.0 s off; correlation")


def test_a_truncated_subtitle_leaves_speech_without_lines() -> None:
    speech, cues = film()
    v = check(speech, [c for c in cues if c.start_ms < 450_000])
    assert not v.ok and v.empty == 1
    assert v.reason.startswith("part 6 of 6 has speech but no subtitle lines; correlation")


def quiet_third_part() -> tuple[Speech, list[Cue]]:
    speech, cues = film()
    speech[20_000:30_000] = False
    return speech, [c for c in cues if not 195_000 <= c.start_ms < 300_000]


def test_a_dialogue_free_part_is_set_aside() -> None:
    v = check(*quiet_third_part())
    assert v.ok and (v.readable, v.empty) == (5, 1)


@pytest.mark.parametrize(("frames", "ok"), [(190, True), (200, False)])
def test_the_quiet_limit_is_under_two_percent(frames: int, ok: bool) -> None:
    speech, cues = quiet_third_part()
    speech[25_000 : 25_000 + frames] = True
    assert check(speech, cues).ok is ok


def test_fewer_than_four_readable_parts_is_rejected() -> None:
    speech, cues = film()
    speech[30_000:] = False
    v = check(speech, [c for c in cues if c.start_ms < 295_000])
    assert not v.ok and v.readable == 3
    assert v.reason.startswith("only 3 of 6 parts have enough subtitle lines")


def test_one_weak_part_passes_on_centre_only() -> None:
    speech, cues = film()
    speech[20_000:30_000] = film(seed=22, seconds=100)[0]
    centre, downmix = check(speech, cues), check(speech, cues, centre=False)
    assert (centre.agreeing, centre.dissenting) == (5, 0)
    assert centre.ok and not downmix.ok
    assert downmix.reason.startswith("only 5 of 6 readable parts agree; correlation")
    assert downmix.reason.endswith("downmix")


def test_the_correlation_minimum_is_inclusive() -> None:
    speech, cues = film()
    late = moved(cues, -0.9)
    at = check_timing(speech, late, centre=True, min_correlation=0.0).correlation
    assert check_timing(speech, late, centre=True, min_correlation=at).ok
    above = float(np.nextafter(at, 1.0))
    assert not check_timing(speech, late, centre=True, min_correlation=above).ok


@pytest.mark.parametrize(("shift", "agreeing"), [(-0.9, 6), (1.2, 0)])
def test_a_part_agrees_within_one_second(shift: float, agreeing: int) -> None:
    speech, cues = film()
    v = check_timing(speech, moved(cues, shift), centre=True, min_correlation=0.0)
    assert v.agreeing == agreeing


@pytest.mark.parametrize(("end_ms", "readable"), [(255_000, 6), (254_990, 5)])
def test_a_part_needs_five_seconds_of_lines(end_ms: int, readable: int) -> None:
    speech, cues = quiet_third_part()
    speech[25_000:25_500] = True
    v = check(speech, [*cues, Cue(250_000, end_ms, "x")])
    assert (v.readable, v.ok) == (readable, readable == 6)


def test_a_cue_counts_for_at_most_ten_seconds() -> None:
    assert cue_track([Cue(0, 60_000, "x")], 100_00).sum() == 1000


def test_cue_times_round_to_frames_as_the_thresholds_were_measured() -> None:
    # Deliberately ms / 1000 * 100, not ms / 10: 545 ms is frame 55 (not 54) at either end.
    assert cue_track([Cue(545, 1000, "x")], 200).sum() == 45
    assert cue_track([Cue(0, 545, "x")], 200).sum() == 55


def test_cue_frames_outside_the_film_are_dropped() -> None:
    assert cue_track([Cue(9_000, 12_000, "x")], 1000).sum() == 100


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "case", ["no cues", "past the end", "silent", "ten second film", "no speech data"]
)
def test_degenerate_input_is_a_rejection_not_an_error(case: str) -> None:
    speech, cues = film()
    if case == "no cues":
        cues = []
    elif case == "past the end":
        cues = moved(cues, 10_000.0)
    elif case == "silent":
        speech = np.zeros_like(speech)
    elif case == "ten second film":
        speech = speech[:1000]
    else:
        speech = speech[:0]
    v = check(speech, cues)
    assert not v.ok and v.reason
