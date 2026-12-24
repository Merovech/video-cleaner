"""Small helpers shared by the plan, calibrate, status/report and subtitle timing tests (no media,
no tools)."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import pytest

from video_cleaner.config import Settings
from video_cleaner.probe import MediaInfo, VideoStream
from video_cleaner.state import State
from video_cleaner.subtitles.textfmt import Cue

MTIME = 1_700_000_000.0

T = TypeVar("T")


def call_beside_a_fifo(path: Path, call: Callable[[], T]) -> T:
    """Make a FIFO at *path* and give the result of *call*, which must not wait for a writer."""
    if sys.platform == "win32":
        pytest.skip("no FIFOs on Windows")
    os.mkfifo(path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(call)
        try:
            return future.result(timeout=5)
        except TimeoutError:
            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))  # lets the stuck reader go
            raise AssertionError("the call waited on the FIFO") from None


def link_folder(link: Path, target: Path) -> None:
    """Make *link* a link to the folder *target*: a junction on Windows, which needs no rights."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def synthetic_speech(seed: int = 7, seconds: int = 600) -> tuple[npt.NDArray[np.bool_], list[Cue]]:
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


def moved(cues: Sequence[Cue], shift_s: float, after_s: float = 0.0) -> list[Cue]:
    """*cues* with those starting at *after_s* or later shifted by *shift_s*."""
    ms = int(shift_s * 1000)
    return [
        Cue(c.start_ms + ms, c.end_ms + ms, c.text) if c.start_ms >= after_s * 1000 else c
        for c in cues
    ]


def make_info(path: Path, size: int, mtime: float = MTIME) -> MediaInfo:
    return MediaInfo(
        path=path,
        size=size,
        mtime=mtime,
        duration_s=100.0,
        container="matroska,webm",
        video=VideoStream(
            codec="h264",
            width=1920,
            height=1080,
            pix_fmt="yuv420p",
            fps=23.976,
            bit_rate=None,
            transfer="bt709",
            dv_profile=None,
            field_order="progressive",
        ),
        audio=(),
        subtitles=(),
        chapters=0,
        cover_art=0,
    )


def add_record(
    state: State,
    path: Path,
    decision: str,
    reasons: Sequence[str],
    *,
    size: int = 1000,
    est: int = 0,
    parts: Sequence[Path] = (),
    mtime: float = MTIME,
) -> None:
    """Upsert a planned record the way survey would."""
    state.upsert_file(
        make_info(path, size, mtime),
        decision=decision,
        reasons=reasons,
        est_saving_bytes=est,
        parts=parts,
    )


def tmp_settings(tmp_path: Path) -> Settings:
    """Settings whose folders all live in *tmp_path* (the same ones `write_config` writes)."""
    return Settings(
        library_root=tmp_path / "library",
        scratch_dir=tmp_path / "scratch",
        completed_dir=tmp_path / "completed",
        state_db=tmp_path / "appdata" / "state.db",
        log_dir=tmp_path / "appdata" / "logs",
    )


def write_config(tmp_path: Path, **changes: Path) -> Path:
    """A config file for `tmp_settings` (outputs outside the library), with *changes* applied.

    Creates the library folder.
    """
    base = tmp_settings(tmp_path)
    values: dict[str, Path] = {
        name: getattr(base, name)
        for name in ("library_root", "scratch_dir", "completed_dir", "state_db", "log_dir")
    }
    values.update(changes)
    values["library_root"].mkdir(parents=True, exist_ok=True)
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "".join(f"{k} = '{v.as_posix()}'\n" for k, v in values.items()), encoding="utf-8"
    )
    return cfg
