"""Command-line interface for video-cleaner."""

import logging
import os
import sqlite3
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from video_cleaner import attended, logarchive, moving, planning, power, shared
from video_cleaner import calibrate as _calibrate
from video_cleaner import credentials as _credentials
from video_cleaner import doctor as doctor_mod
from video_cleaner import runner as _runner
from video_cleaner import start as _start
from video_cleaner import survey as _survey
from video_cleaner.config import ConfigError, Settings, default_config_path, load_settings
from video_cleaner.consolefmt import Level, counted, encodable, gib, print_tagged
from video_cleaner.decide import Action
from video_cleaner.instancelock import AlreadyRunning, instance_lock, subs_lock_path_for
from video_cleaner.logging_setup import printable, register_secrets, setup_logging
from video_cleaner.manifest import ManifestError, read_manifest
from video_cleaner.paths import OutputInLibrary, outputs_outside_library
from video_cleaner.progress import (
    ProgressMode,
    Reporter,
    RichReporter,
    make_reporter,
)
from video_cleaner.state import State, StateError, SubtitleStatus
from video_cleaner.subtitles import job as _job
from video_cleaner.subtitles import lookup as _lookup
from video_cleaner.subtitles.models import QuotaInfo
from video_cleaner.subtitles.quota import format_utc
from video_cleaner.tools import ToolNotFound, Tools, locate_tools

app = typer.Typer(
    name="video-cleaner",
    help="Re-encode a video library to HEVC with x265, safely and non-destructively.",
    no_args_is_help=True,
    add_completion=False,
    # A traceback must never print local variables: `auth` holds the values being stored.
    pretty_exceptions_show_locals=False,
)
subs_app = typer.Typer(
    name="subs",
    help="Look up, inspect and retry the subtitles of files that have none.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)
app.add_typer(subs_app, name="subs")

# Unprobeable files listed in the survey summary; the CSV has all of them.
MAX_LISTED_UNPROBEABLE = 20
EXIT_INTERRUPTED = 130  # 128 + SIGINT, the shell convention for Ctrl+C

RootOption = Annotated[
    Path | None, typer.Option("--root", help="Survey this folder instead of library_root.")
]
ConfigOption = Annotated[
    Path | None,
    typer.Option(
        "--config", help=r"Config file (default %LOCALAPPDATA%\video-cleaner\config.toml)."
    ),
]
VerboseOption = Annotated[
    int, typer.Option("--verbose", "-v", count=True, help="More console logging.")
]
QuietOption = Annotated[bool, typer.Option("--quiet", "-q", help="Warnings only on the console.")]
ProgressOption = Annotated[
    ProgressMode,
    typer.Option(
        "--progress",
        help="Progress display: auto (live bar on a terminal, plain lines otherwise), "
        "rich (always the live bar) or plain (always plain lines).",
    ),
]
UntilOption = Annotated[
    str | None,
    typer.Option("--until", help="Stop at this time of day (HH:MM), in the middle of a film too."),
]
LookupUntilOption = Annotated[
    str | None,
    typer.Option("--until", help="Start no new file after this time of day (HH:MM)."),
]
MaxHoursOption = Annotated[
    float | None,
    typer.Option("--max-hours", help="Stop after N hours, in the middle of a film too."),
]
OnlyOption = Annotated[
    Path | None, typer.Option("--path", help="Only process this file or folder.")
]
LogFileOption = Annotated[
    Path | None,
    typer.Option("--log-file", help="Write this run's log here instead of log_dir."),
]


def _check_level(check: doctor_mod.Check) -> Level:
    if check.ok:
        return Level.OK
    return Level.FAIL if check.required else Level.WARN


@app.command()
def doctor(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config", help=r"Config file (default %LOCALAPPDATA%\video-cleaner\config.toml)."
        ),
    ] = None,
) -> None:
    """Check the environment (ffmpeg, libx265, libvmaf, paths)."""
    # Resolve once with config's own rule, so the permission check covers the loaded file.
    # The explicit/default distinction is kept: a missing default file is not an error.
    config_path = config if config is not None else default_config_path(os.environ)
    settings = _load(config)
    checks = doctor_mod.run_doctor(settings, config_path=config_path)
    for check in checks:
        print_tagged(_check_level(check), f"{check.name}: {check.detail}")
    removed = logarchive.archive_old_logs(settings.log_dir)
    print_tagged(
        Level.INFO, f"logs: archived {len(removed)} old log file(s) from {settings.log_dir}"
    )
    if any(c.required and not c.ok for c in checks):
        raise typer.Exit(code=1)


@app.command("export")
def export_(
    target: Annotated[
        Path, typer.Argument(help="The file to write, for example in a folder on the NAS.")
    ],
    config: ConfigOption = None,
) -> None:
    """Write the plan and all progress to one file, for `import` on another machine."""
    settings = _load(config)
    try:
        done = moving.export_state(settings, target)
    except moving.MoveError as exc:
        _fail(str(exc))
    print_tagged(
        Level.OK,
        f"Exported {counted(done.films, 'film')} and {counted(done.subtitles, 'subtitle')} to "
        f"{done.path} ({done.size / 2**20:.1f} MiB). It holds the names of your films, but no "
        "credentials.",
    )
    for folder in done.left_out:
        print_tagged(
            Level.WARN,
            f"your subtitle folder {folder} is not in the library, so the other machine will not "
            "look there; add it to local_subtitle_dirs there if it can reach it",
        )
    if not done.shared:
        print_tagged(
            Level.WARN,
            "the machines will not know of each other, and both encode the same films if both run; "
            "to prevent that, use `share` on this machine first, then export again",
        )
    _say("On the other machine: setup.ps1 -MoveFile <this file>")


@app.command("import")
def import_(
    source: Annotated[Path, typer.Argument(help="A file made by `export` on the other machine.")],
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Folder for films in progress and finished ones."),
    ],
    library: Annotated[
        Path | None,
        typer.Option("--library", help="The library's path on this machine, if it has another."),
    ] = None,
) -> None:
    """Set this machine up with the work of another one (a file made by `export`)."""
    try:
        done = moving.import_state(source, data_dir, library=library)
    except moving.MoveError as exc:
        _fail(str(exc))
    if done.already_here:
        print_tagged(Level.OK, f"{source} was imported already; nothing was changed")
        return
    if done.old_config is not None:
        print_tagged(Level.INFO, f"The config that was here is now {done.old_config}")
    if done.not_there:
        one = len(done.not_there) == 1
        print_tagged(
            Level.WARN,
            f"{counted(len(done.not_there), 'film')} {'is' if one else 'are'} not in the library "
            f"as {'it was' if one else 'they were'} surveyed (changed, renamed or gone):",
        )
        for path in done.not_there[:MAX_LISTED_FLAGGED]:
            _say(f"  {path}")
        if len(done.not_there) > MAX_LISTED_FLAGGED:
            _say(f"  ... {len(done.not_there) - MAX_LISTED_FLAGGED} more")
    if done.short_of:
        print_tagged(
            Level.WARN,
            f"the largest film needs {gib(done.short_of)} more free disk space than there is; a "
            "run stops when it comes to a film that has no room",
        )
    print_tagged(
        Level.OK,
        f"Imported: {counted(done.to_encode, 'film')} to encode, {done.to_remux} to remux, "
        f"{counted(done.subtitles, 'subtitle')}; library {done.library}; the plan is "
        f"{'accepted' if done.plan_accepted else 'not accepted yet (`start` does that)'}",
    )
    _say("Next: uv run video-cleaner start")


@app.command()
def share(
    folder: Annotated[
        Path,
        typer.Argument(help="A folder on the network, outside the library; made if needed."),
    ],
    config: ConfigOption = None,
) -> None:
    """Let several machines work on one library: each film belongs to the one that takes it."""
    settings = _load(config)
    config_path = config if config is not None else default_config_path(os.environ)
    if config_path is None:
        _fail("LOCALAPPDATA is not set, so there is no config file to add the folder to")
    try:
        done = shared.set_up(settings, folder, config_path)
    except shared.SharedListError as exc:
        _fail(str(exc))
    print_tagged(
        Level.OK,
        f"This machine is {printable(done.name)} in the shared list {folder.absolute()}, where it "
        f"has {counted(done.taken, 'film')}, {done.finished} finished",
    )
    for rec, entry in done.lost:
        print_tagged(
            Level.WARN,
            f"{printable(rec.path.name)} was begun here, but {entry.owner} has taken it; it is "
            "left to that machine",
        )
    _say("On each other machine: `share` with the same folder, or `export` here and `import` there")


@app.command()
def release(
    machine: Annotated[
        str, typer.Argument(help="Its name in `status`, for example of a machine that is gone.")
    ],
    config: ConfigOption = None,
) -> None:
    """Give back the films another machine took and has not finished, so that any can take them."""
    settings = _load(config)
    try:
        with State.open(settings.state_db) as state:
            others = shared.open_list(settings, state)
            if others is None:
                _fail("this machine works alone: there is no shared list (see `share`)")
            freed = others.release(machine)
    except (shared.SharedListError, StateError) as exc:
        _fail(str(exc))
    print_tagged(Level.OK, f"{counted(len(freed), 'film')} of {printable(machine)} free again")
    for entry in freed:
        _say(f"  {printable(entry.film)}")


def _shared_list_lines(entries: Iterable[shared.Entry]) -> Iterator[str]:
    """One line per machine in the shared list, this one first."""
    known: dict[tuple[bool, str], list[bool]] = {}
    unreadable = []
    for entry in entries:
        if entry.machine:
            known.setdefault((not entry.mine, entry.owner), []).append(entry.finished)
        else:
            unreadable.append(entry.path)
    for (other, name), finished in sorted(known.items()):
        here = "" if other else " (this machine)"
        yield f"  {name}{here}: {counted(len(finished), 'film')}, {sum(finished)} finished"
    if unreadable:
        yield (
            f"  {len(unreadable)} {'entry' if len(unreadable) == 1 else 'entries'} cannot be read, "
            "so nobody works on the film; if no run is starting right now, delete "
            + ", ".join(str(path) for path in unreadable)
        )


def _fail(message: str) -> NoReturn:
    print_tagged(Level.FAIL, message, stderr=True)
    raise typer.Exit(code=2)


def _load(config: Path | None) -> Settings:
    """Settings from *config*, or exit 2 with the configuration error."""
    try:
        return load_settings(config)
    except ConfigError as exc:
        _fail(f"config error: {exc}")


def _logging(settings: Settings, verbose: int, quiet: bool, log_file: Path | None) -> Path:
    """Start the run log; ``--quiet`` wins over ``-v``. Returns the log file.

    A ``--log-file`` under the library root is refused (exit 2) before it is created.
    """
    if log_file is not None:
        try:
            outputs_outside_library(settings, extra=(("log file", log_file),))
        except OutputInLibrary as exc:
            _fail(str(exc))
    return setup_logging(
        settings.log_dir,
        verbosity=-1 if quiet else verbose,
        log_file=log_file,
        file_level=logging.getLevelName(settings.log_file_level),
    )


def _tools() -> Tools:
    """The located ffmpeg, ffprobe and mkvmerge, or exit 2 naming the missing one."""
    try:
        return locate_tools()
    except ToolNotFound as exc:
        _fail(str(exc))


@contextmanager
def _open_reporter(
    settings: Settings, progress: ProgressMode = ProgressMode.AUTO
) -> Iterator[Reporter]:
    """The console reporter for a long command, closed (live display stopped) on the way out."""
    reporter = make_reporter(settings, is_tty=sys.stdout.isatty(), mode=progress)
    try:
        yield reporter
    finally:
        if isinstance(reporter, RichReporter):
            reporter.close()


def _say(text: str = "") -> None:
    """Print a plain line to stdout; file names never break a narrow-encoding console."""
    typer.echo(encodable(text, sys.stdout))


def _print_survey_summary(root: Path, result: _survey.SurveyResult) -> None:
    files = sum(result.counts.values())
    _say(f"Survey of {root}: {files} files, {gib(result.total_bytes)}")
    for action in Action:
        _say(f"  {action.value:<12} {result.counts.get(action, 0)}")
    _say(f"Estimated saving: {gib(result.est_saving_bytes)} (placeholder until calibration)")
    _say(
        f"Flagged: {result.counts.get(Action.FLAG, 0)} "
        f"(unprobeable: {len(result.unprobeable)}, "
        f"unrepresentable: {len(result.unrepresentable)})"
    )
    for path, reason in result.unprobeable[:MAX_LISTED_UNPROBEABLE]:
        _say(f"  unprobeable: {path}: {reason}")
    if len(result.unprobeable) > MAX_LISTED_UNPROBEABLE:
        _say(f"  ... {len(result.unprobeable) - MAX_LISTED_UNPROBEABLE} more in the CSV")
    for path in result.unrepresentable:
        _say(f"  unrepresentable: {path!r}")
    _say(f"Multi-part groups: {len(result.groups)}")
    for group in result.groups:
        _say(f"  {group.output_name}: {', '.join(p.name for p in group.parts)}")
    _say(f"CSV: {result.csv_path}")


@app.command()
def survey(
    root: RootOption = None,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
    progress: ProgressOption = ProgressMode.AUTO,
) -> None:
    """Scan the library and probe every file (read-only)."""
    settings = _load(config)
    surveyed = settings.library_root if root is None else root
    try:
        _survey.check_outputs_outside(settings, surveyed)
    except _survey.SurveyError as exc:
        _fail(str(exc))
    _logging(settings, verbose, quiet, log_file)
    tools = _tools()
    with _open_reporter(settings, progress) as reporter:
        try:
            # Under the lock of `subs resolve`: a survey replaces rows a lookup is working on.
            with (
                instance_lock(subs_lock_path_for(settings.state_db)),
                State.open(settings.state_db) as state,
            ):
                result = _survey.run_survey(settings, tools, state, reporter, root=root)
        except (_survey.SurveyError, ToolNotFound, AlreadyRunning) as exc:
            _fail(str(exc))
        except KeyboardInterrupt:
            print_tagged(
                Level.WARN,
                "survey interrupted; probing changes no records until the recording step, and "
                "running the survey again is always safe",
                stderr=True,
            )
            raise typer.Exit(code=EXIT_INTERRUPTED) from None
    _print_survey_summary(surveyed, result)


def _load_outside_library(config: Path | None) -> Settings:
    """Settings, refusing (exit 2) any output location under the library root.

    Called by every command before it creates a log file, the state database or any output.
    """
    settings = _load(config)
    try:
        _runner.refuse_outputs_in_library(settings)
    except _runner.RunRefused as exc:
        _fail(str(exc))
    return settings


def _require_state(settings: Settings) -> None:
    if not settings.state_db.is_file():
        _fail(f"no state database at {settings.state_db}: run `survey` first")


MAX_LISTED_FLAGGED = 20
HASH_PREFIX = 12


def _print_plan_summary(report: planning.PlanReport, csv_path: Path, digest: str) -> None:
    _say(f"Plan: {len(report.rows)} files, {gib(report.total_bytes)}")
    for action in Action:
        _say(f"  {action.value:<12} {report.counts.get(action.value, 0)}")
    _say(f"Estimated saving still to do: {gib(report.est_saving_bytes)}")
    _say(f"Multi-part groups: {len(report.groups)}")
    for group in report.groups:
        _say(f"  {group.output_name} ({group.action}): {', '.join(p.name for p in group.parts)}")
    flagged = [r for r in report.rows if r.action == Action.FLAG.value]
    _say(f"Flagged: {len(flagged)}")
    for row in flagged[:MAX_LISTED_FLAGGED]:
        _say(f"  {row.path}: {planning.LIST_SEPARATOR.join(row.reasons)}")
    if len(flagged) > MAX_LISTED_FLAGGED:
        _say(f"  ... {len(flagged) - MAX_LISTED_FLAGGED} more in the CSV")
    for note in report.notes:
        _say(f"Note: {note}")
    _say(f"CSV: {csv_path}")
    _say(f"Plan hash: {digest}")
    _say("Review the CSV, then acknowledge it with `video-cleaner plan --ack`.")


@app.command()
def plan(
    ack: Annotated[
        bool, typer.Option("--ack", help="Acknowledge the plan last written by `plan`.")
    ] = False,
    retry: Annotated[
        Path | None,
        typer.Option(
            "--retry",
            help="Put a file a run left alone or flagged back in the queue (surveyed path).",
        ),
    ] = None,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
) -> None:
    """Write the plan (what happens to each file, and why) or acknowledge it."""
    settings = _load_outside_library(config)
    _require_state(settings)
    _logging(settings, verbose, quiet, log_file)
    if retry is not None:
        if ack:
            _fail("give either --ack or --retry, not both")
        try:
            with State.open(settings.state_db) as state:
                rec = state.requeue(retry)
        except KeyError as exc:
            _fail(str(exc.args[0]))
        except StateError as exc:
            _fail(str(exc))
        _say(f"Requeued {rec.path}: {rec.status.value} ({rec.decision})")
        return
    csv_path = settings.state_db.parent / planning.PLAN_CSV
    hash_path = settings.state_db.parent / planning.PLAN_HASH
    try:
        with State.open(settings.state_db) as state:
            report = planning.build_plan(state)
            if ack:
                current = planning.plan_hash(report)
                if planning.read_plan_hash(hash_path) != current:
                    _fail(
                        "run `plan` first and review it (the plan changed, for example because a "
                        "subtitle was found or went stale, or it was not written)"
                    )
                if not report.rows:
                    _fail("the plan is empty: run `survey` first")
                planning.accept_plan(state, report)
                _say(f"Plan acknowledged: {current}")
                return
            digest = planning.write_plan_report(report, csv_path)
            planning.write_plan_hash(hash_path, digest)
    except (planning.PlanError, StateError) as exc:
        _fail(str(exc))
    _print_plan_summary(report, csv_path, digest)


def _approve_calibration(
    settings: Settings, vmaf_target: float | None, crf_max: int | None
) -> None:
    if vmaf_target is None or crf_max is None:
        _fail("--approve needs both --vmaf-target and --crf-max")
    problem = _calibrate.approval_problem(settings, vmaf_target, crf_max)
    if problem:
        _fail(problem)
    _require_state(settings)  # never creates an empty database
    try:
        with State.open(settings.state_db) as state:
            if state.calibration_swept() is None:
                _fail(
                    "no calibration sweep has been run: run `calibrate --samples N` and review "
                    "the table before approving"
                )
            state.approve_calibration(vmaf_target, crf_max)
    except StateError as exc:
        _fail(str(exc))
    _say(f"Calibration approved: vmaf_target {vmaf_target:g}, crf_max {crf_max}")
    _say(f"Stored in {settings.state_db}; `run` uses these values instead of the config ones.")


@app.command()
def calibrate(
    samples: Annotated[
        int | None, typer.Option("--samples", help="Encode N sample files at CRF 17/20/23/26.")
    ] = None,
    approve: Annotated[
        bool, typer.Option("--approve", help="Approve a VMAF target and CRF ceiling for runs.")
    ] = False,
    vmaf_target: Annotated[
        float | None,
        typer.Option(
            "--vmaf-target", help="With --approve: VMAF target (guard_mean_floor to 100)."
        ),
    ] = None,
    crf_max: Annotated[
        int | None, typer.Option("--crf-max", help="With --approve: highest CRF a run may use.")
    ] = None,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
    progress: ProgressOption = ProgressMode.AUTO,
) -> None:
    """Calibrate CRF selection on sample clips, or approve the calibration."""
    settings = _load_outside_library(config)
    if approve:
        if samples is not None:
            _fail("give either --samples N or --approve, not both")
        _approve_calibration(settings, vmaf_target, crf_max)
        return
    if vmaf_target is not None or crf_max is not None:
        _fail("--vmaf-target and --crf-max are only used with --approve")
    if samples is None:
        _fail("give --samples N to run the calibration, or --approve to approve one")
    if samples < 1:
        _fail(f"--samples must be at least 1, got {samples}")
    engine = _calibrate.default_engine()
    _require_state(settings)
    _logging(settings, verbose, quiet, log_file)
    tools = _tools()
    with _open_reporter(settings, progress) as reporter:
        try:
            with State.open(settings.state_db) as state:
                rows = _calibrate.run_calibration(
                    settings, tools, state, reporter, samples=samples, engine=engine
                )
        except (
            _calibrate.CalibrationError,
            _runner.RunRefused,
            AlreadyRunning,
            StateError,
        ) as exc:
            _fail(str(exc))
        except KeyboardInterrupt:
            print_tagged(Level.WARN, "calibration interrupted; nothing was approved", stderr=True)
            raise typer.Exit(code=EXIT_INTERRUPTED) from None
    _say(_calibrate.format_calibration_table(rows))
    _say(f"Table: {settings.state_db.parent / _calibrate.CALIBRATION_TXT}")
    _say(
        f"Side-by-side clips: {settings.completed_dir / _calibrate.CLIPS_FOLDER} "
        "(newest folder: this sweep)"
    )
    _say("Approve with `video-cleaner calibrate --approve --vmaf-target X --crf-max Y`.")


def _print_run_summary(
    summary: _runner.RunSummary, changed_hint: str = "run `plan`, review it, then `plan --ack`"
) -> None:
    print_tagged(
        Level.INFO,
        f"Run: completed {summary.completed}, left alone {summary.left_alone}, "
        f"flagged {summary.flagged}, retry {summary.retry}; saved {gib(summary.bytes_saved)}",
    )
    if summary.stop_reason:
        print_tagged(Level.WARN, f"Run stopped: {summary.stop_reason}")
    elif summary.stopped_by_deadline:
        print_tagged(
            Level.INFO,
            f"Stopped at {datetime.now():%H:%M}, the stop time; the next run carries on from here",
        )
    else:
        print_tagged(Level.OK, "Run ended: queue finished")
    if summary.changed_since_start:
        n = summary.changed_since_start
        print_tagged(
            Level.WARN,
            f"{counted(n, 'file')} changed after the run started (a subtitle was "
            f"found or the plan was updated): {changed_hint}",
        )
    if summary.left_to_others:
        n = summary.left_to_others
        print_tagged(
            Level.INFO,
            f"{counted(n, 'file')} {'is' if n == 1 else 'are'} left to other machines "
            "(`status` names them)",
        )
    if summary.waiting_on_subtitles:
        n = summary.waiting_on_subtitles
        print_tagged(
            Level.INFO,
            f"{counted(n, 'file')} waiting on subtitles skipped "
            "(`run --include-unresolved` runs them without one)",
        )


@app.command()
def run(
    until: UntilOption = None,
    max_hours: MaxHoursOption = None,
    path: OnlyOption = None,
    include_unresolved: Annotated[
        bool,
        typer.Option(
            "--include-unresolved",
            help="Also run files whose subtitle lookup is not finished, without a subtitle.",
        ),
    ] = False,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
    progress: ProgressOption = ProgressMode.AUTO,
) -> None:
    """Execute the acknowledged plan."""
    settings = _load_outside_library(config)
    _require_state(settings)  # never creates an empty database
    try:
        deadline = _runner.deadline_from(until, max_hours, datetime.now())
    except ValueError as exc:
        _fail(str(exc))
    log_path = _logging(settings, verbose, quiet, log_file)
    tools = _tools()
    with _open_reporter(settings, progress) as reporter, power.keep_awake():
        try:
            with State.open(settings.state_db) as state:
                summary = _runner.run_queue(
                    settings,
                    tools,
                    state,
                    reporter,
                    deadline=deadline,
                    only=path,
                    current_log=log_path,
                    include_unresolved=include_unresolved,
                )
        except (
            _runner.PlanNotAcknowledged,
            _runner.CalibrationNotApproved,
            _runner.RunRefused,
            AlreadyRunning,
            StateError,
        ) as exc:
            _fail(str(exc))
        except KeyboardInterrupt:
            print_tagged(
                Level.WARN,
                "run interrupted; the next run carries on from here",
                stderr=True,
            )
            raise typer.Exit(code=EXIT_INTERRUPTED) from None
    _print_run_summary(summary)
    print_tagged(Level.INFO, f"Log: {log_path}")
    if summary.stop_reason:
        raise typer.Exit(code=1)


def _has_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


class _AtTheTerminal:
    """The calibration questions of `start`, for whoever is at the terminal (`_start.Person`)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def is_there(self, within_s: float) -> bool:
        print_tagged(
            Level.WARN,
            "a calibration has to be approved before anything is encoded: press Enter within "
            f"{within_s:.0f} seconds to do that now",
        )
        return attended.wait_for_enter(within_s)

    def approve(self, table: str) -> tuple[float, int] | None:
        settings = self._settings
        _say(table)
        _say(f"Side-by-side clips: {settings.completed_dir / _calibrate.CLIPS_FOLDER}")
        try:
            while True:
                vmaf_target = typer.prompt("VMAF target", type=float, default=settings.vmaf_target)
                crf_max = typer.prompt(
                    "Highest CRF a run may use", type=int, default=settings.crf_max
                )
                problem = _calibrate.approval_problem(settings, vmaf_target, crf_max)
                if not problem:
                    break
                print_tagged(Level.WARN, problem)
            approved = typer.confirm("Use these values for every run?")
        except typer.Abort:  # Ctrl+C at a prompt
            raise KeyboardInterrupt from None
        return (vmaf_target, crf_max) if approved else None


@app.command()
def start(
    until: UntilOption = None,
    max_hours: MaxHoursOption = None,
    path: OnlyOption = None,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
    progress: ProgressOption = ProgressMode.AUTO,
) -> None:
    """Do everything: survey, look up subtitles, accept the plan, encode. Carries on where the
    last start stopped."""
    settings = _load_outside_library(config)
    try:
        deadline = _runner.deadline_from(until, max_hours, datetime.now())
    except ValueError as exc:
        _fail(str(exc))
    log_path = _logging(settings, verbose, quiet, log_file)
    tools = _tools()
    with _open_reporter(settings, progress) as reporter, power.keep_awake():
        try:
            done = _start.run_start(
                settings,
                tools,
                reporter,
                deadline=deadline,
                only=path,
                current_log=log_path,
                person=_AtTheTerminal(settings) if _has_terminal() else None,
            )
        except _start.StartFailed as exc:
            print_tagged(Level.FAIL, str(exc), stderr=True)
            raise typer.Exit(code=1) from None
        except (
            _survey.SurveyError,
            _calibrate.CalibrationError,
            _runner.CalibrationNotApproved,
            _runner.PlanNotAcknowledged,
            _runner.RunRefused,
            AlreadyRunning,
            StateError,
            ToolNotFound,
            sqlite3.Error,
        ) as exc:
            _fail(str(exc))
        except KeyboardInterrupt:
            print_tagged(
                Level.WARN, "interrupted; run `start` again to carry on from here", stderr=True
            )
            raise typer.Exit(code=EXIT_INTERRUPTED) from None
    if done.run is None:
        print_tagged(Level.INFO, f"Stopped: {_start.STOPPED_EARLY}")
    else:
        _print_run_summary(done.run, changed_hint="the next `start` takes them")
    print_tagged(Level.INFO, done.queue)
    print_tagged(Level.INFO, f"Log: {log_path}")
    if done.run is not None and done.run.stop_reason:
        raise typer.Exit(code=1)


LAST_EVENTS = 10


def _local_time(line: str) -> str:
    """*line* (an ISO timestamp, then words) with the time as the clock on the wall shows it."""
    when, _, words = line.partition(" ")
    return f"{datetime.fromisoformat(when).astimezone():%Y-%m-%d %H:%M}, {words}"


def _look_at_shared_list(
    settings: Settings, state: State
) -> tuple[list[str], frozenset[tuple[str, int, float]]]:
    """What `status` says about the shared list, and the keys of the films others have."""
    try:
        others = shared.open_list(settings, state)
        if others is None:
            return [], frozenset()
        lines = [
            f"Shared list: {settings.shared_list_dir}",
            *_shared_list_lines(others.entries().values()),
        ]
        return lines, others.elsewhere(state)
    except shared.SharedListError as exc:
        return [f"Warning: {exc}"], frozenset()


@app.command()
def status(config: ConfigOption = None) -> None:
    """Show file counts, plan and calibration approval, and the latest events."""
    settings = _load_outside_library(config)
    if not settings.state_db.is_file():
        _say(f"No state database at {settings.state_db} yet: run `survey` first.")
        return
    try:
        with State.open(settings.state_db) as state:
            counts, members = planning.status_counts(state)
            acknowledged = state.plan_acknowledged()
            plan = planning.build_plan(state)
            current = planning.plan_hash(plan)
            calibration = state.calibration()
            events = state.events(LAST_EVENTS)
            last_run = state.last_run()
            shared_lines: list[str] = []
            elsewhere: frozenset[tuple[str, int, float]] = frozenset()
            if settings.shared_list_dir is not None:
                shared_lines, elsewhere = _look_at_shared_list(settings, state)
            queue = planning.queue_line(state, elsewhere)
    except StateError as exc:
        _fail(str(exc))
    _say(f"Last run: {'none yet' if last_run is None else _local_time(last_run)}")
    _say(queue)
    for line in shared_lines:
        _say(line)
    _say(f"Files: {sum(counts.values())} (stale history left out)")
    for st, n in counts.items():
        _say(f"  {st.value:<12} {n}")
    _say(f"Multi-part members: {members} (counted with their group)")
    waiting = plan.waiting_on_subtitles
    _say(f"Files waiting on subtitles: {waiting} (`run` skips queued ones until one is found)")
    if acknowledged is None:
        _say("Plan acknowledged: no (run `plan`, review it, then `plan --ack`)")
    else:
        match = "matches the current plan" if acknowledged == current else planning.PLAN_CHANGED
        _say(f"Plan acknowledged: yes ({acknowledged[:HASH_PREFIX]}), {match}")
    if calibration is None:
        _say("Calibration approved: no (run `calibrate`)")
    else:
        vmaf_target, crf_max = calibration
        _say(f"Calibration approved: yes (vmaf_target {vmaf_target:g}, crf_max {crf_max})")
    _say(f"Last {len(events)} event(s), newest first:")
    for line in events:
        _say(f"  {line}")


def _print_results(results: planning.ResultsReport, csv_path: Path) -> None:
    _say(f"Completed: {len(results.entries)}")
    _say(f"Saved: {gib(results.bytes_saved)}")
    _say(f"Subtitles added: {sum(1 for e in results.entries if e.subtitle)}")
    if results.unchanged:
        tally = {v: results.unchanged.count(v) for v in planning.UNCHANGED_VERDICTS}
        _say(
            "Original unchanged: "
            + ", ".join(f"{verdict} {n}" for verdict, n in tally.items())
            + " (only a 'yes' entry may replace its original)"
        )
        for entry, verdict in zip(results.entries, results.unchanged, strict=True):
            _say(f"  {verdict}: {entry.completed}")
    _say(f"Left alone: {results.left_alone}")
    if results.replace:
        _say(f"Replace (Dolby Vision profile 5, no HDR10 fallback): {len(results.replace)}")
        for path in results.replace:
            _say(f"  {path}")
    _say(f"Flagged: {len(results.flagged)}")
    for path, reason in results.flagged:
        _say(f"  {path}: {reason}")
    _say(f"Retry: {len(results.retry)}")
    for path, reason in results.retry:
        _say(f"  {path}: {reason}")
    _say(f"CSV: {csv_path}")


@app.command()
def report(
    config: ConfigOption = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Results CSV (default report.csv beside the state DB)."),
    ] = None,
) -> None:
    """Write a CSV of the results so far and print a summary."""
    settings = _load_outside_library(config)
    csv_path = settings.state_db.parent / planning.REPORT_CSV if output is None else output
    try:
        outputs_outside_library(settings, extra=(("report", csv_path),))
    except OutputInLibrary as exc:
        _fail(str(exc))
    _require_state(settings)
    try:
        entries = read_manifest(settings.completed_dir / _runner.MANIFEST_NAME)
    except FileNotFoundError:
        entries = []
    except (ManifestError, OSError) as exc:
        _fail(f"manifest unreadable: {exc}")
    try:
        with State.open(settings.state_db) as state:
            results = planning.build_results(entries, state, library_root=settings.library_root)
        planning.write_results_csv(results, csv_path)
    except (planning.PlanError, StateError) as exc:
        _fail(str(exc))
    _print_results(results, csv_path)


def _auth_status(store: _credentials.CredentialStore) -> None:
    """One tagged line per credential name: whether it is set, never its value."""
    for name in _credentials.ALL_NAMES:
        source = _credentials.source_of(store, os.environ, name)
        if source is None:
            print_tagged(Level.WARN, f"{name}: not set")
        else:
            print_tagged(
                Level.OK, f"{name}: set" + (" (environment)" if source == "environment" else "")
            )


def _auth_clear(store: _credentials.CredentialStore) -> None:
    for name in _credentials.ALL_NAMES:
        store.delete(name)
        print_tagged(Level.OK, f"cleared {name}")


def _auth_prompt(store: _credentials.CredentialStore) -> None:
    """Ask for the three login values (hidden), then store them; nothing is stored unless all
    three were given and none holds a control character."""
    labels = {
        _credentials.API_KEY: "OpenSubtitles API key",
        _credentials.USERNAME: "OpenSubtitles username",
        _credentials.PASSWORD: "OpenSubtitles password",
    }
    values: dict[str, str] = {}
    for name, label in labels.items():
        typed = _credentials.without_terminal_marks(str(typer.prompt(label, hide_input=True)))
        # A password is kept exactly as typed (spaces can be part of it); the other two are
        # identifiers, where stray spaces are a paste accident.
        values[name] = typed if name == _credentials.PASSWORD else typed.strip()
    blank = [name for name, value in values.items() if not value.strip()]
    if blank:
        _fail(f"{', '.join(blank)}: a value is required; nothing was stored")
    garbled = [name for name, value in values.items() if _credentials.has_control_characters(value)]
    if garbled:
        _fail(
            f"{', '.join(garbled)}: holds a control character (a key press or a terminal code "
            "was taken as text); nothing was stored, so type or paste it again"
        )
    register_secrets([*values.values(), values[_credentials.PASSWORD].strip()])
    # A token cached for the previous login is no longer valid. It goes first, so a write that
    # fails part-way never leaves a new key beside the old login's token.
    store.delete(_credentials.TOKEN)
    for name, value in values.items():
        store.set(name, value)
        print_tagged(Level.OK, f"stored {name}")


@app.command()
def auth(
    status: Annotated[
        bool, typer.Option("--status", help="Show which credentials are set (never the values).")
    ] = False,
    clear: Annotated[
        bool, typer.Option("--clear", help="Delete every stored OpenSubtitles credential.")
    ] = False,
    config: ConfigOption = None,
) -> None:
    """Store the OpenSubtitles API key, username and password (prompted, never as arguments)."""
    if status and clear:
        _fail("--status and --clear cannot be used together")
    _load(config)  # a bad config is reported the same way as for every other command
    try:
        store = _credentials.open_store()
        if isinstance(store, _credentials.FileStore):
            print_tagged(Level.INFO, f"credential store: owner-only file {store.path}")
        else:
            print_tagged(Level.INFO, "credential store: system keyring")
        if status:
            _auth_status(store)
        elif clear:
            _auth_clear(store)
        else:
            _auth_prompt(store)
    except (typer.Exit, typer.Abort):
        raise
    except _credentials.CredentialError as exc:
        _fail(f"credentials: {exc}")
    except Exception as exc:  # the store's own error type; its text could hold a value
        _fail(f"credentials: {type(exc).__name__}")


# --- subs: subtitle lookups ------------------------------------------------------------------


def _print_subs_summary(done: _lookup.LookupResult) -> None:
    summary = done.summary
    print_tagged(Level.INFO, summary.describe())
    reason = summary.stopped_reason
    if not reason:
        print_tagged(Level.OK, "Finished: every wanted subtitle was looked up")
    elif _job.is_failure(reason) or reason == _job.INTERRUPTED:
        print_tagged(Level.WARN, f"Stopped: {reason}")
    else:
        print_tagged(Level.INFO, f"Stopped: {reason}")
    if done.held_back:
        print_tagged(Level.INFO, done.held_back)
    if done.plan_changed:
        print_tagged(
            Level.INFO,
            "The plan changed: run `plan`, review it, then `plan --ack` before the next `run`",
        )


@subs_app.command("resolve")
def subs_resolve(
    limit: Annotated[
        int | None, typer.Option("--limit", help="Look up at most N files this time.")
    ] = None,
    until: LookupUntilOption = None,
    path: Annotated[Path | None, typer.Option("--path", help="Only this file or folder.")] = None,
    config: ConfigOption = None,
    verbose: VerboseOption = 0,
    quiet: QuietOption = False,
    log_file: LogFileOption = None,
    progress: ProgressOption = ProgressMode.AUTO,
) -> None:
    """Look up a subtitle for every file that waits for one (sidecar, local, OpenSubtitles)."""
    settings = _load_outside_library(config)
    _require_state(settings)  # never creates an empty database
    if limit is not None and limit < 1:
        _fail(f"--limit must be at least 1, got {limit}")
    try:
        deadline = _runner.deadline_from(until, None, datetime.now())
    except ValueError as exc:
        _fail(str(exc))
    _logging(settings, verbose, quiet, log_file)
    tools = _tools()
    try:
        _lookup.check_aligner()
    except _lookup.LookupUnavailable as exc:
        _fail(str(exc))
    with _open_reporter(settings, progress) as reporter, power.keep_awake():
        try:
            # Its own lock: a `run` may be active beside it.
            with (
                instance_lock(subs_lock_path_for(settings.state_db)),
                State.open(settings.state_db) as state,
            ):
                done = _lookup.look_up(
                    settings, tools, state, reporter, limit=limit, deadline=deadline, only=path
                )
        except (
            _lookup.LookupUnavailable,
            AlreadyRunning,
            StateError,
            ToolNotFound,
            sqlite3.Error,
        ) as exc:
            _fail(str(exc))
        except KeyboardInterrupt:
            print_tagged(
                Level.WARN, "subtitle lookup interrupted; what was stored stays", stderr=True
            )
            raise typer.Exit(code=EXIT_INTERRUPTED) from None
    _print_subs_summary(done)
    if done.summary.stopped_reason == _job.INTERRUPTED:
        raise typer.Exit(code=EXIT_INTERRUPTED)
    if _job.is_failure(done.summary.stopped_reason):
        raise typer.Exit(code=1)


def _quota_line(quota: QuotaInfo | None, now: datetime) -> str:
    if quota is None:
        return "OpenSubtitles downloads left: unknown (no download has been counted yet)"
    if now >= quota.reset_at:
        return (
            "OpenSubtitles downloads left: unknown (the stored allowance renewed at "
            f"{format_utc(quota.reset_at)}; the next download shows the new one)"
        )
    return (
        f"OpenSubtitles downloads left: {quota.remaining} (renews at {format_utc(quota.reset_at)})"
    )


@subs_app.command("status")
def subs_status(config: ConfigOption = None) -> None:
    """Show subtitle counts per status, the download allowance and the files waiting."""
    settings = _load_outside_library(config)
    if not settings.state_db.is_file():
        _say(f"No state database at {settings.state_db} yet: run `survey` first.")
        return
    try:
        with State.open(settings.state_db) as state:
            counts = state.subtitle_counts()
            quota = state.quota()
            waiting = planning.build_plan(state).waiting_on_subtitles
            held_back = _job.held_back_line(state)
    except StateError as exc:
        _fail(str(exc))
    _say(f"Subtitle records: {sum(counts.values())}")
    for st in SubtitleStatus:
        _say(f"  {st.value:<12} {counts[st]}")
    _say(_quota_line(quota, datetime.now(UTC)))
    _say(f"Files waiting on subtitles: {waiting}")
    if held_back:
        _say(held_back)


@subs_app.command("retry")
def subs_retry(
    path: Annotated[
        Path,
        typer.Option("--path", help="The file (or a part of a multi-part film) to look up again."),
    ],
    config: ConfigOption = None,
) -> None:
    """Make an unavailable or unclear subtitle wanted again, so `subs resolve` tries it afresh."""
    settings = _load_outside_library(config)
    _require_state(settings)
    try:
        with State.open(settings.state_db) as state:
            changed, message = _job.retry_subtitle(state, path, settings.subtitle_cache_dir)
    except StateError as exc:
        _fail(str(exc))
    if not changed:
        print_tagged(Level.WARN, message)
        raise typer.Exit(code=1)
    _say(message)
