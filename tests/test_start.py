"""The `start` command: every step in order, one stop time, and what may and may not stop it.

The survey, the plan and the run are the real ones; the probe, the encoder, the calibration engine
and the subtitle job are faked.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from test_runner import Fakes, _cli_config, _info, _source
from video_cleaner import (
    attended,
    calibrate,
    credentials,
    planning,
    power,
    runner,
    stopping,
    survey,
)
from video_cleaner import cli as cli_module
from video_cleaner.config import Settings, load_settings
from video_cleaner.instancelock import (
    AlreadyRunning,
    instance_lock,
    lock_path_for,
    subs_lock_path_for,
)
from video_cleaner.probe import MediaInfo, ProbeError
from video_cleaner.state import State, Status, SubtitleRecord, SubtitleStatus
from video_cleaner.subtitles import align, speech
from video_cleaner.subtitles import job as job_module
from video_cleaner.subtitles.job import DEADLINE_REACHED, INTERRUPTED, NOT_ANSWERING, JobSummary
from video_cleaner.tools import ToolNotFound, Tools

TOOLS = Tools(Path("ffmpeg"), Path("ffprobe"), Path("mkvmerge"))
LONG_AGO = datetime.now() - timedelta(hours=1)


class Rig:
    """A library in a temporary folder, `start`, and a record of which steps ran."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.monkeypatch = monkeypatch
        self.config = _cli_config(tmp_path)
        self.settings: Settings = load_settings(self.config)
        self.steps: list[str] = []
        self.fakes = Fakes()
        self.job_result: JobSummary | BaseException = JobSummary(0, 1, 0, 0, "")
        self.job_effect: Callable[[State], None] = self._nothing_found
        self.job_calls: list[dict[str, Any]] = []
        self.probed: list[Path] = []
        self.sweeps = 0
        self.subs_lock_held_at_accept: bool | None = None

        real_survey, real_queue = survey.run_survey, runner.run_queue

        def run_survey(*args: Any, **kwargs: Any) -> survey.SurveyResult:
            self.steps.append("survey")
            return real_survey(*args, probe_fn=self._probe, hash_fn=lambda _p: None, **kwargs)

        def run_queue(*args: Any, **kwargs: Any) -> runner.RunSummary:
            self.steps.append("run")
            return real_queue(*args, pipeline=self.fakes.pipeline(), **kwargs)

        def accept(*args: Any) -> planning.PlanChanges:
            self.steps.append("plan")
            try:
                with instance_lock(subs_lock_path_for(self.settings.state_db)):
                    self.subs_lock_held_at_accept = False
            except AlreadyRunning:
                self.subs_lock_held_at_accept = True
            return real_accept(*args)

        real_accept = planning.accept_plan
        monkeypatch.setattr(survey, "run_survey", run_survey)
        monkeypatch.setattr(runner, "run_queue", run_queue)
        monkeypatch.setattr(planning, "accept_plan", accept)
        monkeypatch.setattr(job_module, "run_resolve_job", self._job)
        monkeypatch.setattr(calibrate, "run_calibration", self._sweep)
        monkeypatch.setattr(cli_module, "locate_tools", lambda: TOOLS)
        monkeypatch.setattr(credentials, "open_store", lambda env=None: None)
        monkeypatch.setattr(credentials, "load_credentials", lambda store: None)
        runs = align.ProbeResult(True, "runs")
        monkeypatch.setattr(align, "probe_ffsubsync", lambda: runs)
        monkeypatch.setattr(speech, "probe_detector", lambda: runs)

    def _probe(self, path: Path, tools: Tools, reporter: Any) -> MediaInfo:
        self.probed.append(path)
        st = path.stat()
        return _info(path, st.st_size, st.st_mtime)

    @staticmethod
    def _nothing_found(state: State) -> None:
        for sub in state.wanted_subtitles():
            state.set_subtitle(
                SubtitleRecord(sub.path, sub.size, sub.mtime, SubtitleStatus.UNAVAILABLE)
            )

    def _job(self, settings: Settings, state: State, ctx: Any, **kwargs: Any) -> JobSummary:
        self.steps.append("subtitles")
        self.job_calls.append(kwargs)
        if isinstance(self.job_result, BaseException):
            raise self.job_result
        self.job_effect(state)
        return self.job_result

    def _sweep(
        self, settings: Settings, tools: Any, state: State, *_a: Any, **kw: Any
    ) -> list[Any]:
        assert kw["lock_held"]
        self.steps.append("calibrate")
        self.sweeps += 1
        (settings.state_db.parent / calibrate.CALIBRATION_TXT).write_text("THE TABLE\n")
        state.record_calibration_sweep()
        return []

    def at_a_terminal(self, answers: str, *, there: Sequence[bool] = (True, True)) -> str:
        """A terminal, and whether somebody presses Enter each time `start` waits for that."""
        presses = iter(there)

        def wait_for_enter(seconds: float) -> bool:
            self.steps.append("wait")
            return next(presses)

        self.monkeypatch.setattr(cli_module, "_has_terminal", lambda: True)
        self.monkeypatch.setattr(attended, "wait_for_enter", wait_for_enter)
        return answers

    def film(self, name: str = "a.avi", size: int = 1000) -> Path:
        return _source(self.settings, name, size)

    def approve(self) -> None:
        with self.state() as state:
            state.approve_calibration(94.5, 23)

    def state(self) -> State:
        return State.open(self.settings.state_db)

    def status(self, path: Path) -> Status:
        with self.state() as state:
            rec = state.get(path)
        assert rec is not None
        return rec.status

    def start(self, *args: str, answers: str | None = None) -> Any:
        return CliRunner().invoke(
            cli_module.app, ["start", "--config", str(self.config), *args], input=answers
        )


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    made = Rig(tmp_path, monkeypatch)
    made.approve()
    return made


def _flat(result: Any) -> str:
    return " ".join(result.output.split())


# --- the whole chain ---------------------------------------------------------------------------


def test_one_start_takes_a_new_film_to_completed(rig: Rig) -> None:
    film = rig.film()
    before = film.read_bytes()
    result = rig.start()
    assert result.exit_code == 0, result.output
    assert rig.steps == ["survey", "subtitles", "plan", "run"]
    assert rig.status(film) is Status.COMPLETED
    assert (rig.settings.completed_dir / "a.mkv").is_file()
    assert film.read_bytes() == before
    text = _flat(result)
    assert "Library: 1 file," in text
    assert "Subtitles: found 0, unavailable 1" in text
    assert "completed 1" in text
    assert "Queue: empty" in text


def test_the_next_start_carries_on_and_says_what_changed(rig: Rig) -> None:
    rig.film("a.avi")
    assert rig.start().exit_code == 0
    new = rig.film("b.avi")
    result = rig.start()
    assert result.exit_code == 0, result.output
    assert "1 new (1 encode)" in _flat(result)
    assert rig.status(new) is Status.COMPLETED
    assert [c[1].name for c in rig.fakes.calls if c[0] == "copy"].count("a.avi") == 1


def test_without_a_wanted_subtitle_nothing_is_looked_up(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.film()
    assert rig.start().exit_code == 0
    rig.steps.clear()

    def no_probe() -> align.ProbeResult:
        raise AssertionError("the aligner is only checked when there is something to look up")

    monkeypatch.setattr(align, "probe_ffsubsync", no_probe)
    assert rig.start().exit_code == 0
    assert rig.steps == ["survey", "plan", "run"]


def test_plan_csv_shows_the_accepted_plan(rig: Rig) -> None:
    rig.film()
    rig.start()
    folder = rig.settings.state_db.parent
    assert "a.avi" in (folder / planning.PLAN_CSV).read_text(encoding="utf-8")
    with rig.state() as state:
        assert planning.read_plan_hash(folder / planning.PLAN_HASH) == state.plan_acknowledged()


def test_the_plan_is_accepted_before_another_lookup_can_change_it(rig: Rig) -> None:
    rig.film()
    rig.start()
    assert rig.subs_lock_held_at_accept is True


def test_the_pc_is_kept_awake_from_the_survey_to_the_end(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def keep_awake() -> Iterator[None]:
        rig.steps.append("awake")
        yield
        rig.steps.append("may sleep")

    monkeypatch.setattr(power, "keep_awake", keep_awake)
    rig.film()
    rig.start()
    assert rig.steps[0] == "awake" and rig.steps[-1] == "may sleep"
    assert "run" in rig.steps


def test_a_plan_csv_open_in_another_program_costs_no_run(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = rig.film()

    def locked(*_args: Any) -> str:
        raise planning.PlanError("cannot write plan.csv: close it if it is open")

    monkeypatch.setattr(planning, "write_plan_report", locked)
    result = rig.start()
    assert result.exit_code == 0, result.output
    assert "cannot write plan.csv" in _flat(result)
    assert rig.status(film) is Status.COMPLETED


def test_path_limits_the_lookup_and_the_run(rig: Rig) -> None:
    inside, outside = rig.film("in/a.avi"), rig.film("out/b.avi")
    result = rig.start("--path", str(inside.parent))
    assert result.exit_code == 0, result.output
    assert rig.job_calls[0]["only"] == inside.parent
    assert rig.status(inside) is Status.COMPLETED
    assert rig.status(outside) is Status.PENDING


# --- one at a time ---------------------------------------------------------------------------


def test_a_second_start_is_refused(rig: Rig) -> None:
    rig.film()
    with instance_lock(lock_path_for(rig.settings.state_db)):
        result = rig.start()
    assert result.exit_code == 2
    assert "only one may run at a time" in _flat(result)
    assert rig.steps == []


def test_a_start_beside_a_subtitle_lookup_is_refused(rig: Rig) -> None:
    rig.film()
    with instance_lock(subs_lock_path_for(rig.settings.state_db)):
        result = rig.start()
    assert result.exit_code == 2
    assert "another `subs resolve` is running" in _flat(result)
    assert rig.steps == []


def test_the_run_lock_is_held_from_the_survey_on_and_released_at_the_end(rig: Rig) -> None:
    rig.film()
    held: list[bool] = []

    def try_lock(state: State) -> None:
        try:
            with instance_lock(lock_path_for(rig.settings.state_db)):
                held.append(False)
        except Exception:
            held.append(True)

    rig.job_effect = try_lock
    rig.start()
    assert held == [True]
    with instance_lock(lock_path_for(rig.settings.state_db)):
        pass


# --- the stop time -----------------------------------------------------------------------------


def _deadline(monkeypatch: pytest.MonkeyPatch, at: datetime) -> None:
    monkeypatch.setattr(runner, "deadline_from", lambda *_args: at)


def test_a_stop_time_during_the_survey_ends_cleanly(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.film()
    _deadline(monkeypatch, LONG_AGO)
    result = rig.start("--until", "07:00")
    assert result.exit_code == 0, result.output
    assert rig.steps == ["survey"]
    assert rig.probed == []
    assert "stop time reached before anything was encoded" in _flat(result)
    with rig.state() as state:
        assert state.plan_acknowledged() is None
        last = state.last_run()
    assert last is not None and "stop time reached before anything was encoded" in last


def test_the_stop_time_reaches_the_lookup_and_the_run(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = rig.film()
    at = datetime.now() + timedelta(hours=5)
    _deadline(monkeypatch, at)
    seen: list[Any] = []
    real = runner.run_queue

    def watch(*args: Any, **kwargs: Any) -> runner.RunSummary:
        seen.append(kwargs["deadline"])
        return real(*args, **{**kwargs, "now": lambda: at})  # the time has come

    monkeypatch.setattr(runner, "run_queue", watch)
    rig.job_result = JobSummary(0, 0, 0, 0, DEADLINE_REACHED)
    result = rig.start("--until", "07:00")
    assert result.exit_code == 0, result.output
    assert rig.job_calls[0]["deadline"] == at
    assert seen == [at]
    assert rig.status(film) is Status.PENDING
    text = _flat(result)
    assert "Stopped at " in text
    assert "Queue: 1 file left" in text and "next: a.avi" in text


@pytest.mark.parametrize("step", ["survey", "subtitles", "plan"])
def test_the_stop_time_counts_in_every_step_before_the_run(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    rig.film()
    with rig.state() as state:
        state.approve_calibration(94.5, 23)
    _deadline(monkeypatch, datetime.now() + timedelta(hours=5))
    due: dict[str, bool] = {}

    def noted(name: str) -> None:
        signal = stopping._stop_due
        due[name] = signal is not None

    real_survey, real_accept = survey.run_survey, planning.accept_plan

    def run_survey(*args: Any, **kwargs: Any) -> survey.SurveyResult:
        noted("survey")
        return real_survey(*args, **kwargs)

    def accept(*args: Any) -> planning.PlanChanges:
        noted("plan")
        return real_accept(*args)

    monkeypatch.setattr(survey, "run_survey", run_survey)
    monkeypatch.setattr(planning, "accept_plan", accept)
    rig.job_effect = lambda _state: noted("subtitles")
    rig.start("--until", "07:00")
    assert due[step]


def test_a_stopped_film_is_named_and_the_next_start_carries_on_with_it(rig: Rig) -> None:
    film = rig.film()
    rig.film("b.avi")
    rig.fakes.pieces = True
    rig.fakes.fail["encode_pieces"] = lambda _p: stopping.StopRequested()
    result = rig.start()
    assert result.exit_code == 0, result.output
    text = _flat(result)
    assert "Stopped at " in text and "Paused: a.avi (" in text
    assert "Queue: 2 files left" in text
    shown = CliRunner().invoke(cli_module.app, ["status", "--config", str(rig.config)])
    assert "Paused: a.avi (" in _flat(shown)
    rig.fakes.fail.clear()
    again = rig.start()
    assert again.exit_code == 0, again.output
    assert "Resuming: a.avi (" in _flat(again)
    assert rig.status(film) is Status.COMPLETED


def test_a_bad_stop_time_exits_2_before_anything(rig: Rig) -> None:
    result = rig.start("--until", "25:00")
    assert result.exit_code == 2
    assert "HH:MM" in result.output
    assert rig.steps == []


# --- a subtitle problem never stops the encoding -----------------------------------------------


@pytest.mark.parametrize(
    "outcome",
    [
        JobSummary(0, 0, 0, 0, NOT_ANSWERING),
        JobSummary(0, 0, 1, 0, "quota exhausted until 2030-01-01 00:00 UTC"),
        ToolNotFound("ffsubsync", "not installed"),
        OSError("the subtitle folder is gone"),
        ValueError("a bug on a hostile subtitle"),
    ],
)
def test_a_failed_lookup_does_not_block_encoding(
    rig: Rig, outcome: JobSummary | BaseException
) -> None:
    waiting, ready = rig.film("waiting.avi"), rig.film("ready.avi")

    def only_one(state: State) -> None:
        (sub,) = [s for s in state.wanted_subtitles() if s.path == ready]
        state.set_subtitle(
            SubtitleRecord(sub.path, sub.size, sub.mtime, SubtitleStatus.UNAVAILABLE)
        )

    # The film that is ready was looked up on an earlier day.
    rig.job_effect = only_one
    rig.start("--path", str(rig.settings.library_root / "nothing"))
    with rig.state() as state:
        only_one(state)
    rig.job_effect = lambda _state: None
    rig.job_result = outcome
    result = rig.start()
    assert result.exit_code == 0, result.output
    assert rig.status(ready) is Status.COMPLETED
    assert rig.status(waiting) is Status.PENDING
    text = _flat(result)
    assert "1 file waiting on subtitles skipped" in text
    assert "Queue: empty; 1 file waiting on subtitles" in text


def test_a_lookup_that_leaves_files_waiting_says_how_many(rig: Rig) -> None:
    rig.film("a.avi")
    rig.film("b.avi")
    rig.job_effect = lambda _state: None  # one failed request each: both stay wanted
    rig.job_result = JobSummary(0, 0, 0, 0, "")
    text = _flat(rig.start())
    assert "skipped 0; 2 files still waiting" in text


def test_a_broken_aligner_is_a_warning(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.film()
    broken = align.ProbeResult(False, "no such module")
    monkeypatch.setattr(align, "probe_ffsubsync", lambda: broken)
    result = rig.start()
    assert result.exit_code == 0, result.output
    assert rig.steps == ["survey", "plan", "run"]
    assert "ffsubsync is not usable" in _flat(result)


# --- what does stop it -------------------------------------------------------------------------


def test_an_unreachable_library_exits_1_and_changes_nothing(rig: Rig) -> None:
    rig.settings.library_root.rmdir()
    result = rig.start()
    assert result.exit_code == 1
    assert "unreachable" in _flat(result)
    assert rig.steps == []
    with rig.state() as state:
        last = state.last_run()
    assert last is not None and "failed: the library" in last


def test_when_no_file_can_be_read_nothing_is_run_or_flagged(rig: Rig) -> None:
    film = rig.film("a.avi")
    assert rig.start().exit_code == 0
    new = rig.film("b.avi")

    def broken(path: Path, tools: Tools, reporter: Any) -> MediaInfo:
        raise ProbeError(path, "ffprobe exited with code 127")

    rig._probe = broken  # type: ignore[method-assign]
    rig.steps.clear()
    result = rig.start()
    assert result.exit_code == 1
    text = _flat(result)
    assert "none of the 2 files could be read" in text and "code 127" in text
    assert rig.steps == ["survey"]
    assert rig.status(film) is Status.COMPLETED
    with rig.state() as state:
        assert state.get(new) is None


@pytest.mark.parametrize("folder", ["scratch_dir", "completed_dir"])
def test_an_unusable_output_folder_is_found_before_the_survey(rig: Rig, folder: str) -> None:
    rig.film()
    getattr(rig.settings, folder).write_text("a file, not a folder")
    result = rig.start()
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output and result.exception.__class__ is SystemExit
    assert rig.steps == []
    with rig.state() as state:
        last = state.last_run()
    assert last is not None and "failed: " in last


def test_path_may_name_the_library_through_an_alias(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.film("in/a.avi")
    seen: list[Path] = []
    real = runner.library_spelling

    def spelling(only: Path, root: Path) -> Path:
        seen.append(only)
        return real(root / "in", root)

    monkeypatch.setattr(runner, "library_spelling", spelling)
    result = rig.start("--path", str(Path("M:/in")))
    assert result.exit_code == 0, result.output
    assert seen[0] == Path("M:/in")
    assert rig.job_calls[0]["only"] == rig.settings.library_root / "in"


def test_a_library_without_videos_exits_1(rig: Rig) -> None:
    result = rig.start()
    assert result.exit_code == 1
    assert "no video files" in _flat(result)
    assert "run" not in rig.steps


def test_a_run_that_stops_on_a_problem_exits_1(rig: Rig) -> None:
    rig.film()
    rig.settings.completed_dir.mkdir(parents=True)
    (rig.settings.completed_dir / "manifest.csv").write_text("not,a,manifest\n", encoding="utf-8")
    result = rig.start()
    assert result.exit_code == 1
    assert "manifest unreadable" in _flat(result)
    assert rig.steps == []  # known before anything long is started


def test_a_problem_during_the_run_exits_1(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.film()
    stopped = runner.RunSummary(0, 0, 0, 0, 0, False, "scratch full")
    monkeypatch.setattr(runner, "run_queue", lambda *_a, **_k: stopped)
    result = rig.start()
    assert result.exit_code == 1
    assert "Run stopped: scratch full" in _flat(result)


def test_outputs_in_the_library_are_refused_before_anything_is_created(tmp_path: Path) -> None:
    library = tmp_path / "library"
    config = _cli_config(tmp_path, state_db=library / "state" / "state.db")
    result = CliRunner().invoke(cli_module.app, ["start", "--config", str(config)])
    assert result.exit_code == 2
    assert not (library / "state").exists()


@pytest.mark.parametrize("step", ["survey", "subtitles", "encode"])
def test_ctrl_c_exits_130_whatever_the_step(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    rig.film()
    if step == "survey":

        def interrupted(*_a: Any, **_k: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(survey, "run_survey", interrupted)
    elif step == "subtitles":
        rig.job_result = JobSummary(0, 0, 0, 0, INTERRUPTED)
    else:
        rig.fakes.fail["encode_full"] = lambda _p: KeyboardInterrupt()
    result = rig.start()
    assert result.exit_code == 130
    assert "start` again" in _flat(result)
    if step != "encode":
        assert "run" not in rig.steps
    with rig.state() as state:
        last = state.last_run()
    assert last is not None and "interrupted" in last


def test_a_database_error_exits_2(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.film()

    def broken(*_a: Any, **_k: Any) -> Any:
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(survey, "run_survey", broken)
    result = rig.start()
    assert result.exit_code == 2
    assert "disk I/O error" in result.output


# --- calibration -------------------------------------------------------------------------------


@pytest.fixture
def new_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Rig:
    made = Rig(tmp_path, monkeypatch)
    made.film()
    return made


def test_unattended_without_a_calibration_it_exits_2_and_names_the_command(
    new_install: Rig,
) -> None:
    result = new_install.start()
    assert result.exit_code == 2
    assert "calibrate --samples" in _flat(result)
    assert new_install.steps == []


def test_at_a_terminal_it_calibrates_asks_and_goes_on(new_install: Rig) -> None:
    result = new_install.start(answers=new_install.at_a_terminal("95\n24\ny\n"))
    assert result.exit_code == 0, result.output
    assert new_install.steps == [
        "wait",
        "survey",
        "calibrate",
        "wait",
        "subtitles",
        "plan",
        "run",
    ]
    assert "THE TABLE" in result.output
    with new_install.state() as state:
        assert state.calibration() == (95.0, 24)


def test_values_that_cannot_work_are_asked_again(new_install: Rig) -> None:
    result = new_install.start(answers=new_install.at_a_terminal("10\n24\n95\n24\ny\n"))
    assert result.exit_code == 0, result.output
    assert "must be between" in _flat(result)
    with new_install.state() as state:
        assert state.calibration() == (95.0, 24)


def test_declining_encodes_nothing_and_the_next_start_does_not_sweep_again(
    new_install: Rig,
) -> None:
    result = new_install.start(answers=new_install.at_a_terminal("95\n24\nn\n"))
    assert result.exit_code == 2
    assert "run" not in new_install.steps
    with new_install.state() as state:
        assert state.calibration() is None
    new_install.steps.clear()
    again = new_install.start(answers=new_install.at_a_terminal("95\n24\ny\n"))
    assert again.exit_code == 0, again.output
    assert new_install.sweeps == 1
    assert new_install.steps[:2] == ["wait", "survey"]  # asked at once, not after the survey


@pytest.mark.parametrize("there", [(False,), (True, False)])
def test_a_terminal_with_nobody_at_it_never_waits_forever(
    new_install: Rig, there: tuple[bool, ...]
) -> None:
    result = new_install.start(answers=new_install.at_a_terminal("", there=there))
    assert result.exit_code == 2, result.output
    assert new_install.steps[-1] == "wait"
    assert ("survey" in new_install.steps) is there[0]
    with new_install.state() as state:
        assert state.calibration() is None


def test_an_approval_the_config_no_longer_allows_is_asked_before_the_survey(rig: Rig) -> None:
    rig.film()
    with rig.state() as state:
        state.record_calibration_sweep()
        state.approve_calibration(94.5, 5)  # below crf_min
    (rig.settings.state_db.parent / calibrate.CALIBRATION_TXT).write_text("THE TABLE\n")
    assert rig.start().exit_code == 2
    result = rig.start(answers=rig.at_a_terminal("95\n24\ny\n"))
    assert result.exit_code == 0, result.output
    assert rig.steps[:2] == ["wait", "survey"]
    assert rig.sweeps == 0


# --- run stays strict, status says where things are ----------------------------------------------


def test_run_still_refuses_a_plan_nobody_accepted(rig: Rig) -> None:
    rig.film("a.avi")
    rig.start()
    rig.film("b.avi")
    CliRunner().invoke(cli_module.app, ["survey", "--config", str(rig.config)])
    result = CliRunner().invoke(cli_module.app, ["run", "--config", str(rig.config)])
    assert result.exit_code == 2
    assert "plan --ack" in _flat(result)


def test_status_opens_with_the_last_run_and_the_queue(rig: Rig) -> None:
    rig.film("a.avi")
    rig.start()
    rig.film("Next Film.avi")
    CliRunner().invoke(cli_module.app, ["survey", "--config", str(rig.config)])
    with rig.state() as state:
        rig._nothing_found(state)
    result = CliRunner().invoke(cli_module.app, ["status", "--config", str(rig.config)])
    first, second = result.output.splitlines()[:2]
    # Local time, to the minute (the run ended moments ago, perhaps in the previous one).
    now = datetime.now()
    stamps = [f"{t:%Y-%m-%d %H:%M}" for t in (now, now - timedelta(minutes=1))]
    assert first.startswith(tuple(f"Last run: {s}, queue finished; completed 1" for s in stamps))
    assert second.startswith("Queue: 1 file left") and second.endswith("next: Next Film.avi")


def test_the_stop_time_ends_the_calibration_too(
    new_install: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def encoding(*_args: Any, **_kwargs: Any) -> Any:
        raise stopping.StopRequested

    new_install.at_a_terminal("")
    monkeypatch.setattr(calibrate, "run_calibration", encoding)
    result = new_install.start("--until", "07:00")
    assert result.exit_code == 0, result.output
    assert "stop time reached before anything was encoded" in _flat(result)
    assert "run" not in new_install.steps
