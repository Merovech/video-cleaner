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
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from video_cleaner import calibrate, planning, runner, survey
from video_cleaner.config import Settings
from video_cleaner.consolefmt import Level, counted, gib
from video_cleaner.instancelock import instance_lock, lock_path_for, subs_lock_path_for
from video_cleaner.progress import Reporter, report_done
from video_cleaner.state import State
from video_cleaner.subtitles import job, lookup
from video_cleaner.tools import ToolNotFound, Tools

_log = logging.getLogger(__name__)

#: Films encoded at every calibration CRF on a new install: the smallest, median and largest.
CALIBRATION_SAMPLES = 3
STOPPED_IN_SURVEY = "stop time reached during the survey; nothing was encoded"

#: Shows the calibration table and returns the approved (VMAF target, CRF ceiling), None for no.
AskApproval = Callable[[str], tuple[float, int] | None]


class StartFailed(Exception):
    """A problem to fix before anything can be encoded; the text says what."""


@dataclass(frozen=True)
class StartResult:
    run: runner.RunSummary | None  # None: the stop time came during the survey
    queue: str  # what is left (`planning.queue_line`)


def run_start(
    settings: Settings,
    tools: Tools,
    reporter: Reporter,
    *,
    deadline: datetime | None,
    only: Path | None,
    current_log: Path | None,
    ask: AskApproval | None,
) -> StartResult:
    """Do everything; see the module docstring. *only* limits the lookups and the encodes to a
    file or folder (the survey always covers the library, so the plan stays complete). *ask* is
    None when nobody is there to answer.

    Raises `StartFailed`, or what the step that failed raises: `CalibrationNotApproved`,
    `CalibrationError`, `SurveyError`, `RunRefused`, `AlreadyRunning`, `ToolNotFound`,
    `StateError`. KeyboardInterrupt propagates; the next start carries on from what is stored.
    """
    runner.refuse_outputs_in_library(settings)
    with (
        instance_lock(lock_path_for(settings.state_db)),
        State.open(settings.state_db) as state,
    ):
        if ask is None:
            runner.apply_calibration(settings, state)  # raises when there is none to use
        if not os.path.isdir(settings.library_root):
            raise StartFailed(f"the library {settings.library_root} is unreachable")
        try:
            with instance_lock(subs_lock_path_for(settings.state_db)):
                _survey(settings, tools, state, reporter, deadline)
                _calibrate(settings, tools, state, reporter, ask)
                _look_up(settings, tools, state, reporter, deadline, only)
                _accept_plan(settings, state, reporter)
        except survey.SurveyStopped:
            state.record_last_run(STOPPED_IN_SURVEY)
            return StartResult(None, planning.queue_line(state))
        except KeyboardInterrupt:
            state.record_last_run("interrupted before anything was encoded")
            raise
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
        return StartResult(summary, planning.queue_line(state))


def _survey(
    settings: Settings, tools: Tools, state: State, reporter: Reporter, deadline: datetime | None
) -> None:
    result = survey.run_survey(
        settings,
        tools,
        state,
        reporter,
        stop=lambda: deadline is not None and datetime.now() >= deadline,
    )
    files = sum(result.counts.values())
    if not files:
        raise StartFailed(f"no video files in {settings.library_root}")
    report_done(_log, reporter, f"Library: {counted(files, 'file')}, {gib(result.total_bytes)}")
    if result.unprobeable:
        line = f"{counted(len(result.unprobeable), 'file')} could not be read: {result.csv_path}"
        report_done(_log, reporter, line, Level.WARN)


def _calibrate(
    settings: Settings, tools: Tools, state: State, reporter: Reporter, ask: AskApproval | None
) -> None:
    """Make sure a usable calibration is approved: on a new install, encode the samples (once)
    and ask."""
    try:
        runner.apply_calibration(settings, state)
        return
    except runner.CalibrationNotApproved:
        if ask is None:  # pragma: no cover - checked before the survey, under the same lock
            raise
    table = settings.state_db.parent / calibrate.CALIBRATION_TXT
    if state.calibration_swept() is None or not table.is_file():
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
    report_done(_log, reporter, "Calibration: choose the quality every run will use")
    approved = ask(table.read_text(encoding="utf-8"))
    if approved is None:
        raise runner.CalibrationNotApproved(
            "no calibration was approved, so nothing was encoded; the next `start` asks again "
            "without encoding the samples again"
        )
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
    except (lookup.LookupUnavailable, ToolNotFound, OSError) as exc:
        report_done(_log, reporter, f"Subtitles: {exc}; encoding goes on without them", Level.WARN)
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
