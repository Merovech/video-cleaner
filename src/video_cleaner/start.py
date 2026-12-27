"""What `start` does: every step from the survey to the last encode, in one go.

In order: check the calibration and the library, survey, look up the subtitles that are still
wanted, write and accept the plan, work through the queue. One stop time covers all of it. The
steps are the ones behind `survey`, `calibrate`, `subs resolve`, `plan` and `run`; only the order,
and what may stop the night, is decided here:

- The lock of `run` is held throughout, so nothing else can encode or calibrate meanwhile. The
  lock of `subs resolve` is held until the plan is accepted, so what is accepted is what was
  surveyed and looked up.
- A subtitle problem is a warning. The files that still wait for a subtitle are left out of the
  queue, as in every run, and the others are encoded.
- The plan is accepted without a review; how it differs from the last accepted one is reported
  and logged. The checks on every result (quality, size, verification) are those of `run`.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from video_cleaner import calibrate, planning, runner, shared, stopping, survey
from video_cleaner.config import Settings
from video_cleaner.consolefmt import Level, counted, gib
from video_cleaner.instancelock import instance_lock, lock_path_for, subs_lock_path_for
from video_cleaner.logging_setup import printable
from video_cleaner.progress import Reporter, report_done
from video_cleaner.state import State, StateError
from video_cleaner.subtitles import job, lookup
from video_cleaner.tools import ToolNotFound, Tools

_log = logging.getLogger(__name__)

#: Films encoded at every calibration CRF on a new install: the smallest, median and largest.
CALIBRATION_SAMPLES = 3
STOPPED_EARLY = "stop time reached before anything was encoded"

#: How long to wait for a sign of somebody at the terminal: at the start, and after the samples
#: were encoded (which takes long enough to walk away).
PRESENT_WITHIN_S = 60.0
BACK_WITHIN_S = 600.0


class Person(Protocol):
    """Somebody who may be at the terminal."""

    def is_there(self, within_s: float) -> bool:
        """Ask for a sign of life; False when none comes in time."""
        ...

    def approve(self, table: str) -> tuple[float, int] | None:
        """Show the calibration table; the approved (VMAF target, CRF ceiling), None for no."""
        ...


_ASKS_AGAIN = (
    "nothing was encoded, and the next `start` asks again without encoding the samples again"
)


class StartFailed(Exception):
    """A problem to fix before anything can be encoded; the text says what."""


@dataclass(frozen=True)
class StartResult:
    run: runner.RunSummary | None  # None: the stop time came before the run
    queue: str  # what is left (`planning.queue_line`)


def run_start(
    settings: Settings,
    tools: Tools,
    reporter: Reporter,
    *,
    deadline: datetime | None,
    only: Path | None,
    current_log: Path | None,
    person: Person | None,
) -> StartResult:
    """Do everything; see the module docstring. *only* limits the lookups and the encodes to a
    file or folder (the survey always covers the library, so the plan stays complete). *person* is
    None without a terminal. How it ended is recorded in every case (`State.last_run`).

    Raises `StartFailed`, or what the step that failed raises: `CalibrationNotApproved`,
    `CalibrationError`, `SurveyError`, `RunRefused`, `AlreadyRunning`, `ToolNotFound`,
    `StateError`. KeyboardInterrupt propagates; the next start carries on from what is stored.
    """
    runner.refuse_outputs_in_library(settings)
    if only is not None:
        only = runner.library_spelling(only, settings.library_root)
    with (
        instance_lock(lock_path_for(settings.state_db)),
        State.open(settings.state_db) as state,
    ):
        try:
            with (
                stopping.stop_at(deadline),
                runner.recorded_end(state, "interrupted before anything was encoded"),
                instance_lock(subs_lock_path_for(settings.state_db)),
            ):
                _check_folders(settings)
                _require_calibration_or_person(settings, state, person)
                if _calibration_table(settings, state) is not None:
                    _calibrate(settings, tools, state, reporter, person)  # only a question is left
                _survey(settings, tools, state, reporter)
                _calibrate(settings, tools, state, reporter, person)
                _look_up(settings, tools, state, reporter, deadline, only)
                _accept_plan(settings, state, reporter)
        except stopping.StopRequested:
            state.record_last_run(STOPPED_EARLY)
            return StartResult(None, _queue_line(settings, state))
        summary = runner.run_queue(
            settings,
            tools,
            state,
            reporter,
            deadline=deadline,
            only=only,
            current_log=current_log,
            lock_held=True,
        )
        return StartResult(summary, _queue_line(settings, state))


def _queue_line(settings: Settings, state: State) -> str:
    try:
        return planning.queue_line(state, shared.taken_elsewhere(settings, state))
    except shared.SharedListError as exc:
        return f"{planning.queue_line(state)}; {exc}"


def _check_folders(settings: Settings) -> None:
    """What a run needs, before the survey and the lookups spend time and downloads on it."""
    if not os.path.isdir(settings.library_root):
        raise StartFailed(f"the library {settings.library_root} is unreachable")
    try:
        runner.usable_scratch(settings)
    except runner.RunRefused as exc:
        raise StartFailed(str(exc)) from exc
    problem = runner.delivery_problem(settings)
    if not problem and settings.shared_list_dir is not None:
        problem = shared.problem(settings.shared_list_dir)
    if problem:
        raise StartFailed(problem)


def _survey(settings: Settings, tools: Tools, state: State, reporter: Reporter) -> None:
    result = survey.run_survey(settings, tools, state, reporter)
    files = sum(result.counts.values())
    if not files:
        raise StartFailed(f"no video files in {settings.library_root}")
    if len(result.unprobeable) == files:  # ffprobe is broken, not the whole library
        why = printable(result.unprobeable[0][1])
        raise StartFailed(f"none of the {counted(files, 'file')} could be read: {why}")
    report_done(_log, reporter, f"Library: {counted(files, 'file')}, {gib(result.total_bytes)}")
    if result.unprobeable:
        line = f"{counted(len(result.unprobeable), 'file')} could not be read: {result.csv_path}"
        report_done(_log, reporter, line, Level.WARN)


def _calibration_problem(settings: Settings, state: State) -> str:
    """Why no approved calibration can be used, "" when one can."""
    try:
        runner.apply_calibration(settings, state)
    except runner.CalibrationNotApproved as exc:
        return str(exc)
    return ""


def _calibration_table(settings: Settings, state: State) -> str | None:
    """The table of the last finished calibration, None when there is none."""
    path = settings.state_db.parent / calibrate.CALIBRATION_TXT
    if state.calibration_swept() is None or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def _require_calibration_or_person(settings: Settings, state: State, person: Person | None) -> None:
    problem = _calibration_problem(settings, state)
    if problem and (person is None or not person.is_there(PRESENT_WITHIN_S)):
        raise runner.CalibrationNotApproved(problem)


def _calibrate(
    settings: Settings, tools: Tools, state: State, reporter: Reporter, person: Person | None
) -> None:
    """Make sure a usable calibration is approved: on a new install, encode the samples (once)
    and ask *person*."""
    problem = _calibration_problem(settings, state)
    if not problem:
        return
    if person is None:  # pragma: no cover - `_require_calibration_or_person` came first
        raise runner.CalibrationNotApproved(problem)
    table = _calibration_table(settings, state)
    if table is None:
        calibrate.run_calibration(
            settings,
            tools,
            state,
            reporter,
            samples=CALIBRATION_SAMPLES,
            engine=calibrate.default_engine(),
            lock_held=True,
        )
        # Also takes a live progress bar off the terminal before the question.
        report_done(_log, reporter, "Calibration: the samples are ready")
        table = _calibration_table(settings, state)
        if table is None or not person.is_there(BACK_WITHIN_S):
            raise runner.CalibrationNotApproved(f"nobody answered; {_ASKS_AGAIN}")
    approved = person.approve(table)
    if approved is None:
        raise runner.CalibrationNotApproved(f"no calibration was approved; {_ASKS_AGAIN}")
    state.approve_calibration(*approved)


def _look_up(
    settings: Settings,
    tools: Tools,
    state: State,
    reporter: Reporter,
    deadline: datetime | None,
    only: Path | None,
) -> None:
    """Look up the wanted subtitles, if any; a problem with that is only reported."""
    if not job.open_lookups(state, only):
        return
    try:
        lookup.check_aligner()
        done = lookup.look_up(
            settings, tools, state, reporter, limit=None, deadline=deadline, only=only
        )
    except (StateError, sqlite3.Error):
        raise  # not about subtitles: nothing else would work either
    except Exception as exc:
        known = isinstance(exc, lookup.LookupUnavailable | ToolNotFound | OSError)
        why = printable(exc, 300) if known else f"unexpected {type(exc).__name__}"
        _log.debug("details", exc_info=True)
        report_done(_log, reporter, f"Subtitles: {why}; encoding goes on without them", Level.WARN)
        return
    reason = done.summary.stopped_reason
    if reason == job.INTERRUPTED:
        raise KeyboardInterrupt
    line = done.summary.describe()
    left = job.open_lookups(state, only)
    if left:
        line += f"; {counted(left, 'file')} still waiting"
    if reason:
        line += f"; stopped: {reason}"
    report_done(_log, reporter, line, Level.WARN if job.is_failure(reason) else Level.INFO)


def _accept_plan(settings: Settings, state: State, reporter: Reporter) -> None:
    report = planning.build_plan(state)
    folder = settings.state_db.parent
    csv_path = folder / planning.PLAN_CSV
    where = f"see {csv_path}"
    try:
        digest = planning.write_plan_report(report, csv_path)
        planning.write_plan_hash(folder / planning.PLAN_HASH, digest)
    except planning.PlanError as exc:  # open in a spreadsheet: not worth a night's work
        report_done(_log, reporter, str(exc), Level.WARN)
        where = f"{planning.PLAN_CSV} still shows an older one"
    changes = planning.accept_plan(state, report)
    report_done(_log, reporter, f"Plan: {changes.describe()}; accepted, {where}")
