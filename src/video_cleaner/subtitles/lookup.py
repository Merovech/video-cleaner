"""One subtitle lookup from start to finish: the checks before it, the client, and the job.

`subs resolve` and `start` both use this. A problem that keeps a lookup from starting is a
`LookupUnavailable`: `subs resolve` ends with it, while `start` only warns and goes on encoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from video_cleaner import credentials, planning
from video_cleaner.config import Settings
from video_cleaner.consolefmt import Level, print_tagged
from video_cleaner.progress import Reporter
from video_cleaner.state import State
from video_cleaner.subtitles import align, job, speech
from video_cleaner.subtitles.local import index_local_folders
from video_cleaner.subtitles.opensubtitles import (
    ApiEndpoint,
    AuthError,
    OpenSubtitlesClient,
    UrllibTransport,
)
from video_cleaner.subtitles.resolve import ResolveContext
from video_cleaner.tools import Tools


class LookupUnavailable(Exception):
    """No lookup can start; the text says why and never holds a credential."""


@dataclass(frozen=True)
class LookupResult:
    summary: job.JobSummary
    held_back: str  # about the wanted subtitles a run has already dealt with, "" for none
    plan_changed: bool  # the plan (`planning.plan_hash`) is not what it was before the job


def _client(settings: Settings, reporter: Reporter) -> OpenSubtitlesClient | None:
    """The OpenSubtitles client, or None (with a notice) when no credentials are stored.

    An unreadable credential store or a key that cannot be sent is `LookupUnavailable`; the
    message names the kind of error, never a value.
    """
    try:
        store = credentials.open_store()
        creds = credentials.load_credentials(store)
    except credentials.CredentialError as exc:
        raise LookupUnavailable(f"credentials: {exc}") from None
    except Exception as exc:  # the store's own error type; its text could hold a value
        raise LookupUnavailable(f"credentials: {type(exc).__name__}") from None
    if creds is None:
        print_tagged(
            Level.INFO,
            "no OpenSubtitles credentials: sidecar and local folders only; run `auth` to add them",
        )
        return None
    try:
        return OpenSubtitlesClient(
            creds,
            store,
            UrllibTransport(domain=settings.opensubtitles_domain),
            reporter,
            endpoint=ApiEndpoint.from_settings(settings),
        )
    except AuthError as exc:
        raise LookupUnavailable(f"credentials: {exc}") from None


def check_aligner() -> None:
    """Raise `LookupUnavailable` unless ffsubsync and the speech detector start. Every candidate,
    sidecar and local ones too, is aligned and checked with them, so a broken one is found before
    any film's audio is read or any OpenSubtitles download is spent."""
    _check_started("ffsubsync", align.probe_ffsubsync(), " (or `uv pip install ffsubsync`)")
    _check_started("speech detector", speech.probe_detector())


def _check_started(name: str, result: align.ProbeResult, other_fix: str = "") -> None:
    """A timeout gets no install hint."""
    if result.ok:
        return
    hint = "" if result.timed_out else f"; run `uv sync`{other_fix}"
    raise LookupUnavailable(f"{name} is not usable ({result.detail}){hint}; nothing was looked up")


def look_up(
    settings: Settings,
    tools: Tools,
    state: State,
    reporter: Reporter,
    *,
    limit: int | None,
    deadline: datetime | None,
    only: Path | None,
) -> LookupResult:
    """Run the subtitle job. The caller holds the lock of `subs resolve`
    (`instancelock.subs_lock_path_for`) and has called `check_aligner`."""
    client = _client(settings, reporter)
    local_index = index_local_folders(
        settings.local_subtitle_dirs, max_bytes=settings.subtitle_max_bytes
    )
    if settings.local_subtitle_dirs:
        print_tagged(Level.INFO, f"local subtitle folders: {len(local_index)} files indexed")
    ctx = ResolveContext(
        settings=settings,
        tools=tools,
        reporter=reporter,
        local_index=local_index,
        client=client,
    )
    before = planning.plan_hash(planning.build_plan(state))
    summary = job.run_resolve_job(settings, state, ctx, limit=limit, deadline=deadline, only=only)
    changed = planning.plan_hash(planning.build_plan(state)) != before
    return LookupResult(summary, job.held_back_line(state), changed)
