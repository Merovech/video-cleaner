"""What `subs resolve` and `start` share: the checks before a lookup and the lookup itself."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from helpers import MTIME, add_record, tmp_settings
from media import RecordingReporter
from video_cleaner import credentials
from video_cleaner.credentials import CredentialError
from video_cleaner.state import State, SubtitleRecord, SubtitleStatus
from video_cleaner.subtitles import align, job, lookup, speech
from video_cleaner.subtitles.job import JobSummary
from video_cleaner.tools import Tools

TOOLS = Tools(Path("ffmpeg"), Path("ffprobe"), Path("mkvmerge"))
RUNS = align.ProbeResult(True, "runs")


@pytest.mark.parametrize(
    ("module", "name", "what"),
    [(align, "probe_ffsubsync", "ffsubsync"), (speech, "probe_detector", "speech detector")],
)
def test_a_broken_aligner_or_detector_is_named(
    monkeypatch: pytest.MonkeyPatch, module: Any, name: str, what: str
) -> None:
    monkeypatch.setattr(align, "probe_ffsubsync", lambda: RUNS)
    monkeypatch.setattr(speech, "probe_detector", lambda: RUNS)
    lookup.check_aligner()
    monkeypatch.setattr(module, name, lambda: align.ProbeResult(False, "no such module"))
    with pytest.raises(lookup.LookupUnavailable, match=rf"{what} is not usable \(no such module\)"):
        lookup.check_aligner()


def test_an_unreadable_credential_store_is_a_lookup_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(env: Any = None) -> Any:
        raise CredentialError("no usable keyring")

    monkeypatch.setattr(credentials, "open_store", broken)
    settings = tmp_settings(tmp_path)
    with (
        State.open(settings.state_db) as state,
        pytest.raises(lookup.LookupUnavailable, match="credentials: no usable keyring"),
    ):
        lookup.look_up(
            settings, TOOLS, state, RecordingReporter(), limit=None, deadline=None, only=None
        )


def test_the_result_says_whether_the_plan_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_settings(tmp_path)
    film = settings.library_root / "a.avi"

    def finds_one(_settings: Any, state: State, _ctx: Any, **_kwargs: Any) -> JobSummary:
        state.set_subtitle(
            SubtitleRecord(film, 1000, MTIME, SubtitleStatus.FOUND, cache_path=Path("c.srt"))
        )
        return JobSummary(1, 0, 0, 0, "")

    monkeypatch.setattr(credentials, "open_store", lambda env=None: None)
    monkeypatch.setattr(credentials, "load_credentials", lambda store: None)
    monkeypatch.setattr(job, "run_resolve_job", finds_one)
    with State.open(settings.state_db) as state:
        add_record(state, film, "encode", ("x",))
        state.ensure_wanted(film, 1000, MTIME, english_audio=True)
        done = lookup.look_up(
            settings, TOOLS, state, RecordingReporter(), limit=None, deadline=None, only=None
        )
    assert done.plan_changed
    assert done.summary.resolved_found == 1
    assert done.held_back == ""


def test_the_summary_in_words() -> None:
    text = JobSummary(2, 1, 4, 3, "").describe()
    assert text == "Subtitles: found 2, unavailable 1, deferred 4 (allowance), skipped 3"
