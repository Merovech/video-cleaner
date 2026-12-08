"""Aligning a subtitle to a film's speech with ffsubsync, and judging the result.

`align_subtitle` gives ffsubsync the film's speech data (`subtitles.speech`) as its reference, so
ffsubsync does no detection of its own, and it finds the shift (and the frame-rate change, if
any) that makes the subtitle fit. ffsubsync reports the numbers only in its log, and it exits
with 0 even when it failed to sync, so the log is read (`parse_ffsubsync_log`) and the offset and
scale are held to the user's limits (`accept_alignment`). Whatever ffsubsync writes is checked
like any other subtitle (`normalise_subtitle`), and then against the speech data
(`timing.check_timing`): ffsubsync always returns a best fit, and its score says nothing about
whether the fit is right.

ffsubsync's files go to a work folder beside the output and are removed. Nothing here raises for
a tool that fails, times out or writes rubbish: that is a failed `AlignResult`. A tool that is not
installed still raises `ToolNotFound`, like everywhere else.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import re
import shutil
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from video_cleaner.atomicio import read_bytes_capped, write_text_atomic
from video_cleaner.cmdline import flatten
from video_cleaner.config import Settings
from video_cleaner.logging_setup import printable
from video_cleaner.progress import Reporter
from video_cleaner.subtitles.models import AudioSource, SpeechData
from video_cleaner.subtitles.textfmt import (
    NormalisedSubtitle,
    SubtitleRejected,
    normalise_newlines,
    normalise_subtitle,
)
from video_cleaner.subtitles.timing import TimingVerdict, check_timing
from video_cleaner.tools import (
    ToolFailed,
    ToolOutputError,
    ToolResult,
    Tools,
    ToolTimedOut,
    filtered_environ,
    run_captured,
    run_tool,
)

_log = logging.getLogger("video_cleaner.subtitles.align")

#: Overall limit for one ffsubsync run. With speech data as its reference it takes seconds;
#: an hour is far past any healthy run.
ALIGN_TIMEOUT_S = 3600.0
# ffsubsync's log is mostly one line per skipped cue; those warnings come before the report of
# the numbers and a traceback, if any, after it. A log past this cap is cut off at its end, so
# the report can be missing: that fails safe (no numbers, no alignment).
_LOG_READ_CAP_BYTES = 8 * 1024 * 1024
_SCALE_SLACK = 1e-9
#: ffsubsync works on a 100 Hz grid and only looks for offsets inside the window it is given
#: (`--max-offset-seconds`, our limit). When the true offset lies outside, the best candidate
#: inside is at or next to the edge, so an offset within this margin (five samples) of the
#: limit is a clamped search, not a result.
CLAMP_EPSILON_S = 0.05
# The excerpt of ffsubsync's output that goes to the log when a run fails.
_EXCERPT_LINES = 10
_CONSOLE_COLUMNS = "1000"
_EXCERPT_LINE_CHARS = 300
_LABEL_CHARS = 200
WORK_PREFIX = ".align-"
#: A file in every work folder this tool makes: the sweep (`cache.sweep_align_workdirs`) removes
#: only folders that hold it, so a foreign folder with the same prefix is never touched.
ALIGN_MARKER = ".video-cleaner-align"
_STAGED_INPUT = "input.srt"
_STAGED_OUTPUT = "aligned.srt"
_STAGED_LOG = "ffsubsync.log"
_STAGED_SPEECH = "speech.npz"  # ffsubsync knows a speech reference by this extension

_TRACEBACK_MARK = "Traceback (most recent call last)"
_NO_SPEECH_MARK = "Unable to detect speech"

# A number as ffsubsync prints it ("%.3f"), plus the exponent and non-finite forms a different
# version could print; non-finite values are turned into None afterwards.
_NUMBER = r"[-+]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|nan|inf(?:inity)?)(?![\w.])"
# The label starts the message. The message follows a log level ("INFO", optionally after a
# bracketed time, or "INFO:logger:") or starts the line. The console wraps at 80 columns and
# indents what it wraps, so text echoed from a subtitle on a continuation line never matches.
_LINE_START = r"^(?:[ \t]*(?:\[[^\]\n]*\][ \t]*)?INFO(?:[ \t]+|:[\w.]+:)|)"


def _report_pattern(label: str) -> re.Pattern[str]:
    return re.compile(rf"{_LINE_START}{label}:[ \t]*({_NUMBER})", re.MULTILINE | re.IGNORECASE)


_SCORE_RE = _report_pattern("score")
_OFFSET_RE = _report_pattern("offset seconds")
_SCALE_RE = _report_pattern("framerate scale factor")


@dataclass(frozen=True)
class AlignResult:
    """The outcome of aligning one subtitle.

    *reason* is short and safe to log or show (no paths, no subtitle text). The numbers are
    ffsubsync's, when it got far enough to report them (the score is only recorded, never
    judged); *output* is the aligned subtitle, only when *ok*; *timing* is the verdict of the
    timing check, when the alignment got as far as that.
    """

    ok: bool
    reason: str
    offset_s: float | None = None
    scale: float | None = None
    score: float | None = None
    output: Path | None = None
    timing: TimingVerdict | None = None


def _last_number(pattern: re.Pattern[str], text: str) -> float | None:
    matches = pattern.findall(text)
    if not matches:
        return None
    value = float(matches[-1])
    return value if math.isfinite(value) else None


def parse_ffsubsync_log(text: str) -> tuple[float | None, float | None, float | None]:
    """The (offset in seconds, framerate scale factor, score) ffsubsync reported in *text*.

    ffsubsync logs ``score: 5256.000``, ``offset seconds: -3.000`` and
    ``framerate scale factor: 1.000`` as INFO messages on stderr. Each is None when it is not
    there or not a finite number; when a number is reported more than once the last one wins.
    """
    lines = normalise_newlines(text)
    return (
        _last_number(_OFFSET_RE, lines),
        _last_number(_SCALE_RE, lines),
        _last_number(_SCORE_RE, lines),
    )


def accept_alignment(
    offset_s: float | None, scale: float | None, settings: Settings
) -> tuple[bool, str]:
    """Whether ffsubsync's numbers are within the limits, with a reason carrying them.

    Rejected: a missing or non-finite number; an offset beyond ``align_max_offset_s`` seconds
    either way, or within `CLAMP_EPSILON_S` of it (the search was cut off there); a framerate
    scale further than ``align_scale_tolerance`` from 1. Being accepted here does not make the
    alignment right: the timing check decides that.
    """
    missing = [
        name
        for name, value in (("offset", offset_s), ("scale", scale))
        if value is None or not math.isfinite(value)
    ]
    if missing or offset_s is None or scale is None:
        return False, f"ffsubsync did not report a usable {', '.join(missing)}"
    if abs(offset_s) > settings.align_max_offset_s:
        return False, (
            f"offset {offset_s:+.3f} s is beyond the {settings.align_max_offset_s:g} s limit"
        )
    if abs(offset_s) >= settings.align_max_offset_s - CLAMP_EPSILON_S:
        return False, (
            f"offset {offset_s:+.3f} s is at the {settings.align_max_offset_s:g} s search limit, "
            "so the real offset is probably beyond it"
        )
    # ffsubsync tries only fixed ratios (24/23.976, 25/23.976, 25/24 and their inverses, at
    # most about 0.043 from 1) and one inferred from the two lengths, so only the inferred one
    # can exceed a tolerance of 0.05; it is the one that points at a different cut of the film.
    # The small slack keeps a scale exactly at the tolerance (1.05 - 1.0 is not exactly 0.05).
    if abs(scale - 1.0) > settings.align_scale_tolerance + _SCALE_SLACK:
        return False, (
            f"framerate scale {scale:.3f} differs from 1 by more than "
            f"{settings.align_scale_tolerance:g}"
        )
    return True, f"offset {offset_s:+.3f} s, framerate scale {scale:.3f}"


def _child_env(tools: Tools) -> dict[str, str]:
    """The filtered environment with the ffmpeg (and ffprobe) folders first on PATH.

    ffsubsync finds ffmpeg only through PATH. Python's stdio is set to UTF-8 so the log, which
    names the video, is decoded the way `run_tool` reads it, and the console is pinned to plain,
    wide output.
    """
    env = filtered_environ()
    key = next((name for name in env if name.upper() == "PATH"), "PATH")
    folders = list(dict.fromkeys(str(tool.parent) for tool in (tools.ffmpeg, tools.ffprobe)))
    existing = env.get(key, "")
    env[key] = os.pathsep.join([*folders, existing] if existing else folders)
    env["PYTHONIOENCODING"] = "utf-8"
    # ffsubsync logs through rich, which follows these variables: colour codes or a narrow
    # console that wraps a line would make the numbers unreadable.
    for name in ("FORCE_COLOR", "CLICOLOR_FORCE"):
        env.pop(name, None)
    env["NO_COLOR"] = "1"
    env["TERM"] = "dumb"
    env["COLUMNS"] = _CONSOLE_COLUMNS
    return env


def ffsubsync_command() -> list[str]:
    """The interpreter and arguments that start ffsubsync; its own options follow.

    ffsubsync has no __main__ module, so it is run as ffsubsync.ffsubsync, which makes Python
    warn on every start that the module was imported twice; only that warning is silenced.
    The aligner and the `--help` probe (`probe_ffsubsync`, used by `doctor` and `subs resolve`)
    both start it this way. ``-P`` keeps the current folder off the import path, so a module of
    that name planted there (``srt.py``, ``numpy.py``) is never imported in its place.
    """
    return flatten(
        # This interpreter, so the aligner is the one installed with the tool.
        (sys.executable,),
        # Keep the current folder off the import path (a planted module there is never imported).
        ("-P",),
        # Silence only the "imported twice" warning that running ffsubsync.ffsubsync causes.
        ("-W", "ignore::RuntimeWarning:runpy"),
        # ffsubsync has no __main__ module: run the module that holds its entry point.
        ("-m", "ffsubsync.ffsubsync"),
    )


#: How long the `--help` probe may take; importing ffsubsync takes about a second.
PROBE_TIMEOUT_S = 20.0

ProbeRunner = Callable[[Sequence[str], Mapping[str, str]], tuple[int, str]]


@dataclass(frozen=True)
class ProbeResult:
    """Whether a probed program starts; *detail* says why not (a short line, never the command
    line)."""

    ok: bool
    detail: str
    timed_out: bool = False


def _run_probe(
    cmd: Sequence[str], env: Mapping[str, str], timeout_s: float = PROBE_TIMEOUT_S
) -> tuple[int, str]:
    """Run *cmd* (an argument list, no shell) with *env*; (exit code, stdout + stderr).

    It runs in a fresh empty folder, not in the caller's current one (which may be writable by
    others), and the folder is removed afterwards.
    """
    with tempfile.TemporaryDirectory(prefix="vc-probe-", ignore_cleanup_errors=True) as cwd:
        return run_captured(cmd, timeout_s, cwd=cwd, env=env)


def probe_command(
    cmd: Sequence[str],
    run: ProbeRunner | None,
    environ: Mapping[str, str] | None,
    timeout_s: float,
) -> ProbeResult:
    """Run *cmd*, which only has to start and exit, and say whether it did.

    The child gets `filtered_environ` of *environ* (default: this process's). *run* is
    replaceable for tests; by default *cmd* runs in a fresh empty folder for at most *timeout_s*.
    """
    runner = run or partial(_run_probe, timeout_s=timeout_s)
    try:
        code, output = runner(cmd, filtered_environ(environ))
    except subprocess.TimeoutExpired:
        return ProbeResult(False, f"did not answer within {timeout_s:g} s", timed_out=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return ProbeResult(False, f"{type(exc).__name__}: {exc}")
    if code == 0:
        return ProbeResult(True, "runs")
    first = next((line.strip() for line in output.splitlines() if line.strip()), "")
    return ProbeResult(False, first or f"exit {code}")


def probe_ffsubsync(
    run: ProbeRunner | None = None, environ: Mapping[str, str] | None = None
) -> ProbeResult:
    """Start ffsubsync with ``--help`` and say whether it ran.

    The child gets the aligner's filtered environment (`filtered_environ` of *environ*). A broken
    or missing ffsubsync would otherwise only show as every subtitle being rejected, after the
    downloads were spent. *run* is replaceable for tests.
    """
    cmd = flatten(
        tuple(ffsubsync_command()),
        # Print the usage and exit: starts the program without touching any file.
        ("--help",),
    )
    return probe_command(cmd, run, environ, PROBE_TIMEOUT_S)


def _command(reference: Path, staged_in: Path, staged_out: Path, settings: Settings) -> list[str]:
    return [
        *flatten(
            tuple(ffsubsync_command()),
            # The values are attached with "=", so a path that starts with "-" is a value and
            # never an option.
            (f"--srtin={staged_in}",),
            (f"--srtout={staged_out}",),
            # The staged subtitle is validated UTF-8; detecting the encoding could guess wrong.
            ("--encoding", "utf-8"),
            # How far the subtitle may be moved: the user's limit.
            ("--max-offset-seconds", repr(float(settings.align_max_offset_s))),
            # The speech data, after "--" so a path that starts with "-" is not an option.
            ("--", str(reference)),
        )
    ]


@contextlib.contextmanager
def work_folder(parent: Path) -> Iterator[Path]:
    """A new work folder in *parent* (which must exist) for the files of one tool run.

    It holds `ALIGN_MARKER`, so one a killed run left behind is swept later, and it is removed
    with everything in it when the block ends or raises.
    """
    work = Path(tempfile.mkdtemp(prefix=WORK_PREFIX, dir=parent))
    try:
        (work / ALIGN_MARKER).write_text("video-cleaner align work folder", encoding="utf-8")
        yield work
    finally:
        shutil.rmtree(work, ignore_errors=True)


def read_log(path: Path, fallback: str) -> str:
    """The whole stderr log a tool wrote (up to a cap), or *fallback* if there is none."""
    try:
        with path.open("rb") as handle:
            return handle.read(_LOG_READ_CAP_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return fallback


def log_excerpt(log: logging.Logger, label: str, program: str, text: str) -> None:
    """Log the last lines of *program*'s output (redacted, each capped) at WARNING.

    The work folder and the log in it are removed when the run ends, so this is the only place
    the cause (a traceback, a missing module) is kept.
    """
    lines = [line.rstrip() for line in normalise_newlines(text).split("\n") if line.strip()]
    kept = [printable(line, _EXCERPT_LINE_CHARS) for line in lines[-_EXCERPT_LINES:]]
    if kept:
        log.warning("%s: the end of %s's output:\n%s", label, program, "\n".join(kept))


def _failure_reason(text: str, what: str) -> str:
    if _NO_SPEECH_MARK in text:
        return f"{what}: no speech found in the audio"
    return what


def _validated_srt(path: Path, settings: Settings) -> tuple[NormalisedSubtitle | None, str]:
    """(ffsubsync's output as clean cues, "") or (None, why it is unusable)."""
    try:
        raw = read_bytes_capped(path, settings.subtitle_max_bytes)
    except FileNotFoundError:
        return None, "ffsubsync produced no subtitle"
    except OSError:
        return None, "the subtitle ffsubsync produced could not be read"
    if raw is None:
        limit = settings.subtitle_max_bytes
        return None, f"ffsubsync output rejected: subtitle is larger than {limit} bytes"
    if not raw:
        return None, "ffsubsync wrote an empty subtitle"
    try:
        cleaned = normalise_subtitle(
            raw, max_bytes=settings.subtitle_max_bytes, min_cues=settings.subtitle_min_cues
        )
    except SubtitleRejected as exc:
        return None, f"ffsubsync output rejected: {exc}"
    return cleaned, ""


def _run(
    tools: Tools,
    work: Path,
    label: str,
    settings: Settings,
    reporter: Reporter,
    timeout_s: float,
) -> tuple[ToolResult | None, str, str]:
    """Run ffsubsync: (its result, the log text, "") or (None, the log text, why it failed)."""
    log_path = work / _STAGED_LOG
    cmd = _command(work / _STAGED_SPEECH, work / _STAGED_INPUT, work / _STAGED_OUTPUT, settings)
    try:
        result = run_tool(
            cmd,
            label=label,
            reporter=reporter,
            heartbeat_s=settings.heartbeat_s,
            stderr_log=log_path,
            cwd=work,
            env=_child_env(tools),
            timeout_s=timeout_s,
            check=True,
        )
    except ToolFailed as exc:
        text = read_log(log_path, "")
        _log.warning("%s: ffsubsync exited with code %d", label, exc.returncode)
        log_excerpt(_log, label, "ffsubsync", text)
        return None, text, _failure_reason(text, f"ffsubsync exited with code {exc.returncode}")
    except ToolTimedOut as exc:
        text = read_log(log_path, "")
        _log.warning("%s: %s", label, exc)
        log_excerpt(_log, label, "ffsubsync", text)
        return None, text, f"ffsubsync timed out after {exc.timeout_s:g} s"
    except ToolOutputError as exc:
        text = read_log(log_path, "")
        _log.warning("%s: %s", label, exc)
        log_excerpt(_log, label, "ffsubsync", text)
        return None, text, "ffsubsync output could not be read"
    return result, read_log(log_path, result.stderr_tail), ""


def align_subtitle(
    tools: Tools,
    speech: SpeechData,
    subtitle: Path,
    out: Path,
    settings: Settings,
    reporter: Reporter,
    *,
    label: str,
    timeout_s: float = ALIGN_TIMEOUT_S,
) -> AlignResult:
    """Align *subtitle* (already SRT) to *speech* and check the result, writing it to *out*.

    *label* names the video on the console and in the log. ffsubsync's work files live in a
    folder created beside *out* and removed afterwards, and *out* is only written (atomically)
    once the offset and scale are within the limits, the output is a valid subtitle and its
    timing fits *speech*. A failed alignment leaves *out* as it was.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    task = f"align subtitle to {printable(label, _LABEL_CHARS)}"
    with work_folder(out.parent) as work:
        shutil.copyfile(subtitle, work / _STAGED_INPUT)
        np.savez_compressed(work / _STAGED_SPEECH, speech=speech.speech.astype(np.float32))
        result, text, why = _run(tools, work, task, settings, reporter, timeout_s)
        if result is None:
            return AlignResult(ok=False, reason=why)
        if result.returncode != 0:
            _log.warning("%s: ffsubsync exited with code %d", task, result.returncode)
            log_excerpt(_log, task, "ffsubsync", text)
            return AlignResult(
                ok=False,
                reason=_failure_reason(text, f"ffsubsync exited with code {result.returncode}"),
            )
        if _TRACEBACK_MARK in text:
            _log.warning("%s: ffsubsync reported an error", task)
            log_excerpt(_log, task, "ffsubsync", text)
            return AlignResult(
                ok=False, reason=_failure_reason(text, "ffsubsync reported an error")
            )
        offset_s, scale, score = parse_ffsubsync_log(text)
        accepted, numbers = accept_alignment(offset_s, scale, settings)
        if not accepted:
            return AlignResult(False, numbers, offset_s, scale, score)
        aligned, problem = _validated_srt(work / _STAGED_OUTPUT, settings)
        if aligned is None:
            return AlignResult(False, problem, offset_s, scale, score)
        verdict = check_timing(
            speech.speech,
            aligned.cues,
            centre=speech.source is AudioSource.CENTRE,
            min_correlation=settings.align_min_correlation,
        )
        if not verdict.ok:
            reason = f"timing check: {verdict.reason}; {numbers}"
            return AlignResult(False, reason, offset_s, scale, score, timing=verdict)
        write_text_atomic(out, aligned.srt)
        reason = f"{numbers}, {verdict.reason}"
        return AlignResult(True, reason, offset_s, scale, score, out, verdict)
