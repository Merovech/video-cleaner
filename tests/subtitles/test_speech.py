"""Obtaining a film's speech data (ffmpeg and the detector are faked) and caching it."""

from __future__ import annotations

import errno
import io
import itertools
import logging
import shutil
import struct
import subprocess
import sys
import tracemalloc
import wave
import zipfile
from collections import namedtuple
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from helpers import call_beside_a_fifo
from media import RecordingReporter
from video_cleaner.config import Settings
from video_cleaner.probe import AudioStream, MediaInfo, probe
from video_cleaner.progress import Progress
from video_cleaner.subtitles import align, speech
from video_cleaner.subtitles.cache import speech_cache_path, sweep_align_workdirs
from video_cleaner.subtitles.models import AudioSource, SpeechData
from video_cleaner.subtitles.speech import (
    SpeechFailed,
    SpeechUnusable,
    audio_source,
    detector_command,
    get_speech,
    load_speech,
    probe_detector,
    save_speech,
)
from video_cleaner.tools import (
    ToolFailed,
    ToolNotFound,
    ToolOutputError,
    ToolResult,
    Tools,
    ToolTimedOut,
    locate_tools,
    run_tool,
)

CENTRE_CHAIN = "pan=mono|c0=FC,aresample=async=1:first_pts=0"
DOWNMIX_CHAIN = "aresample=async=1:first_pts=0,aformat=channel_layouts=mono"
DURATION_S = 100.0
FULL = 10_000  # the values of a whole film of DURATION_S
#: The room one read of a DURATION_S film needs.
NEEDED = 100 * 32_000 + speech.SPACE_MARGIN_BYTES

DiskUsage = namedtuple("DiskUsage", "total used free")


def talk(share: float, frames: int = FULL) -> npt.NDArray[np.bool_]:
    """Speech data of *frames* values with the first *share* of them true."""
    data = np.zeros(frames, dtype=np.bool_)
    data[: round(frames * share)] = True
    return data


class FakeTools:
    """Stands in for `run_tool`: ffmpeg writes a placeholder WAV, the detector the next result.

    A queued result that is None makes the detector write nothing.
    """

    def __init__(
        self,
        *results: npt.NDArray[Any] | None,
        stderr: Sequence[str] = (),
        read_raises: Exception | None = None,
        detect_raises: Exception | None = None,
    ) -> None:
        self.results = list(results)
        self.stderr = list(stderr)  # what each read prints, in turn
        self.read_raises = read_raises
        self.detect_raises = detect_raises
        self.reads: list[tuple[list[str], dict[str, Any]]] = []
        self.detections: list[tuple[list[str], dict[str, Any]]] = []
        self.chains: list[str] = []
        self.work_dirs: list[Path] = []
        self.wavs_before_read: list[list[str]] = []

    def __call__(self, cmd: Sequence[str], **kwargs: Any) -> ToolResult:
        parts = list(cmd)
        if parts[: len(detector_command())] == detector_command():
            return self._detect(parts, kwargs)
        return self._read(parts, kwargs)

    def _read(self, cmd: list[str], kwargs: dict[str, Any]) -> ToolResult:
        self.reads.append((cmd, kwargs))
        self.chains.append(cmd[cmd.index("-af") + 1])
        wav = Path(cmd[-1])
        self.work_dirs.append(wav.parent)
        assert (wav.parent / align.ALIGN_MARKER).is_file()
        self.wavs_before_read.append(sorted(p.name for p in wav.parent.glob("*.wav")))
        wav.write_bytes(b"placeholder")
        said = self.stderr.pop(0) if self.stderr else ""
        if self.read_raises is not None:
            Path(kwargs["stderr_log"]).write_text("the disk went away\n", encoding="utf-8")
            raise self.read_raises
        return ToolResult(returncode=0, stdout="", stderr_tail=said)

    def _detect(self, cmd: list[str], kwargs: dict[str, Any]) -> ToolResult:
        self.detections.append((cmd, kwargs))
        wav, out = Path(cmd[-2]), Path(cmd[-1])
        assert wav.is_file()
        if self.detect_raises is not None:
            Path(kwargs["stderr_log"]).write_text("RuntimeError: no model\n", encoding="utf-8")
            raise self.detect_raises
        result = self.results.pop(0)
        if result is not None:
            with out.open("wb") as handle:
                np.save(handle, result)
        return ToolResult(returncode=0, stdout="", stderr_tail="")


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        library_root=tmp_path / "library",
        scratch_dir=tmp_path / "scratch",
        completed_dir=tmp_path / "completed",
        state_db=tmp_path / "state.db",
        log_dir=tmp_path / "logs",
        heartbeat_s=7.5,
    )


class Film:
    """A film of `DURATION_S` seconds, its cache file and what `get_speech` needs."""

    def __init__(self, tmp_path: Path, layout: str = "5.1", *, audio: bool = True) -> None:
        self.tools = Tools(
            ffmpeg=tmp_path / "bin" / "ffmpeg",
            ffprobe=tmp_path / "bin" / "ffprobe",
            mkvmerge=tmp_path / "bin" / "mkvmerge",
        )
        self.media = tmp_path / "library" / "film.mkv"
        self.media.parent.mkdir(parents=True)
        self.media.write_bytes(b"not really a video")
        streams = (AudioStream(1, "ac3", "eng", "", layout),) if audio else ()
        self.info = MediaInfo(
            path=self.media,
            size=18,
            mtime=1.0,
            duration_s=DURATION_S,
            container="matroska",
            video=None,
            audio=streams,
            subtitles=(),
            chapters=0,
            cover_art=0,
        )
        self.cache_file = tmp_path / "cache" / "0123456789abcdef-speech.npz"
        self.settings = make_settings(tmp_path)
        self.reporter = RecordingReporter()

    def get(self) -> SpeechData:
        return get_speech(self.tools, self.info, self.cache_file, self.settings, self.reporter)

    def cache_folder(self) -> list[str]:
        folder = self.cache_file.parent
        return sorted(p.name for p in folder.iterdir()) if folder.exists() else []


def patch_run(monkeypatch: pytest.MonkeyPatch, fake: FakeTools) -> FakeTools:
    monkeypatch.setattr(speech, "run_tool", fake)
    return fake


def free_space(monkeypatch: pytest.MonkeyPatch, free: Callable[[], int]) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: DiskUsage(0, 0, free()))


# --- the channel and the commands ----------------------------------------------------------


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        ("", AudioSource.DOWNMIX),
        ("mono", AudioSource.DOWNMIX),
        ("stereo", AudioSource.DOWNMIX),
        ("2.1", AudioSource.DOWNMIX),
        ("quad", AudioSource.DOWNMIX),
        ("4.0", AudioSource.CENTRE),
        ("5.1(side)", AudioSource.CENTRE),
        ("7.1", AudioSource.CENTRE),
    ],
)
def test_layouts(layout: str, expected: AudioSource) -> None:
    assert audio_source(layout) is expected


def test_the_centre_layouts_are_the_ones_with_a_front_centre() -> None:
    expected = (
        "3.0 4.0 3.1 5.0 5.0(side) 4.1 5.1 5.1(side) 6.0 3.1.2 hexagonal 6.1 6.1(back) 7.0 "
        "7.0(front) 7.1 7.1(wide) 7.1(wide-side) 5.1.2 5.1.2(back) octagonal 5.1.4 7.1.2 7.1.4 "
        "7.2.3 9.1.4 9.1.6 hexadecagonal 22.2"
    )
    assert frozenset(expected.split()) == speech.CENTRE_LAYOUTS


def test_the_constants() -> None:
    assert speech.MIN_COVERAGE == 0.98
    assert speech.MIN_SPEECH_SHARE == 0.01
    assert speech.BYTES_PER_S == 32_000
    assert speech.SPACE_MARGIN_BYTES == 200_000_000
    assert speech.READ_TIMEOUT_S == 3600.0
    assert speech.MIN_READ_BYTES_PER_S == 5_000_000
    assert speech.DETECT_TIMEOUT_S == 1800.0
    assert speech.SPEECH_VERSION == 1
    assert speech.MAX_CACHE_BYTES == 4_000_000
    assert speech.MAX_FILM_S == 12 * 3600


def test_the_detector_is_started_with_this_interpreter() -> None:
    assert detector_command() == [
        sys.executable,
        "-P",
        "-m",
        "video_cleaner.subtitles.vad_worker",
    ]


def test_the_cache_file_is_named_after_the_key(tmp_path: Path) -> None:
    assert speech_cache_path(tmp_path, "abc123") == tmp_path / "abc123-speech.npz"


# --- reading and detecting -----------------------------------------------------------------


def test_centre_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, "5.1")
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    result = film.get()
    assert result.source is AudioSource.CENTRE
    assert np.array_equal(result.speech, talk(0.2))
    assert fake.chains == [CENTRE_CHAIN]
    cmd, kwargs = fake.reads[0]
    wav = cmd[-1]
    assert cmd == [
        str(film.tools.ffmpeg),
        "-v", "error",
        "-nostdin",
        "-y",
        "-progress", "pipe:1",
        "-i", str(film.media),
        "-map", "0:a:0",
        "-af", CENTRE_CHAIN,
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        "-t", "107.000",
        wav,
    ]  # fmt: skip
    assert wav.endswith(".wav")
    assert Path(wav).parent.parent == film.cache_file.parent
    assert kwargs["heartbeat_s"] == film.settings.heartbeat_s
    assert kwargs["timeout_s"] == speech.READ_TIMEOUT_S
    assert kwargs["reporter"] is film.reporter
    assert "film.mkv" in kwargs["label"]
    updates = list(kwargs["parser"](["out_time_us=50000000\n", "progress=continue\n"]))
    assert updates == [Progress(percent=50.0, fps=None, speed=None, eta_s=None)]


@pytest.mark.parametrize(
    ("size", "timeout_s"),
    [(18_000_000_000, 3600.0), (90_000_000_000, 18_000.0)],
    ids=["the hour", "longer for a very large file"],
)
def test_the_read_timeout_grows_with_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, timeout_s: float
) -> None:
    # ffmpeg reads the whole file, so a very large one on a slow share needs more than an hour.
    film = Film(tmp_path)
    film.info = replace(film.info, size=size)
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    film.get()
    assert fake.reads[0][1]["timeout_s"] == timeout_s


def test_the_detector_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("VC_OPENSUBTITLES_PASSWORD", "not-for-tools")
    monkeypatch.setenv("SPEECH_TEST_KEPT", "yes")
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    film.get()
    cmd, kwargs = fake.detections[0]
    assert cmd == [*detector_command(), fake.reads[0][0][-1], cmd[-1]]
    assert cmd[-1].endswith(".npy")
    assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
    assert kwargs["env"]["ORT_DISABLE_TELEMETRY"] == "1"
    assert kwargs["env"]["SPEECH_TEST_KEPT"] == "yes"
    assert "VC_OPENSUBTITLES_PASSWORD" not in kwargs["env"]
    assert kwargs["heartbeat_s"] == film.settings.heartbeat_s
    assert kwargs["timeout_s"] == speech.DETECT_TIMEOUT_S
    assert kwargs["cwd"] == fake.work_dirs[0]


def test_the_console_is_told_about_both_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The live display shows nothing until a stage is set.
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2)))
    film.get()
    assert len(film.reporter.stages) == 2
    assert all("film.mkv" in stage for stage in film.reporter.stages)


def test_stereo_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, "stereo")
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    assert film.get().source is AudioSource.DOWNMIX
    assert fake.chains == [DOWNMIX_CHAIN]


def test_silent_centre_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, FakeTools(talk(0.005), talk(0.2)))
    result = film.get()
    assert fake.chains == [CENTRE_CHAIN, DOWNMIX_CHAIN]
    assert result.source is AudioSource.DOWNMIX
    assert np.array_equal(result.speech, talk(0.2))
    assert fake.wavs_before_read == [[], []]  # one WAV at a time
    saved = load_speech(film.cache_file)
    assert saved is not None and saved.source is AudioSource.DOWNMIX


def test_a_second_detection_that_writes_nothing_does_not_reuse_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.005), None))
    with pytest.raises(SpeechFailed):
        film.get()


def test_no_audio_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, audio=False)
    fake = patch_run(monkeypatch, FakeTools())
    with pytest.raises(SpeechUnusable, match="no audio"):
        film.get()
    assert fake.reads == [] and fake.detections == []


def test_too_little_speech(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, "stereo")
    patch_run(monkeypatch, FakeTools(talk(0.009)))
    with pytest.raises(SpeechUnusable, match=r"0\.90%"):
        film.get()
    assert film.cache_folder() == []


def test_one_percent_is_enough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, "stereo")
    patch_run(monkeypatch, FakeTools(talk(0.01)))
    assert film.get().speech.sum() == 100


def test_ninety_eight_percent_coverage_is_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2, 9_800)))
    assert len(film.get().speech) == 9_800


def test_short_clean_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2, 9_799)))
    with pytest.raises(SpeechUnusable, match=r"97\.99%"):
        film.get()
    assert film.cache_folder() == []


def test_an_empty_result_is_a_short_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path, "stereo")
    patch_run(monkeypatch, FakeTools(talk(0.0, 0)))
    with pytest.raises(SpeechUnusable, match=r"0\.00%"):
        film.get()


def test_short_read_with_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2, 9_799), stderr=["Input/output error\n"]))
    with caplog.at_level(logging.INFO), pytest.raises(SpeechFailed):
        film.get()
    assert "Input/output error" in caplog.text
    assert "97.99%" in caplog.text and "20.00%" in caplog.text  # coverage and share
    assert film.cache_folder() == []


def test_too_little_speech_with_errors_is_not_permanent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path, "stereo")
    patch_run(monkeypatch, FakeTools(talk(0.009), stderr=["Invalid data\n"]))
    with pytest.raises(SpeechFailed):
        film.get()


def test_errors_in_the_first_read_still_count_after_the_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.0), talk(0.005), stderr=["Input/output error\n", ""]))
    with pytest.raises(SpeechFailed):
        film.get()


def test_a_good_read_with_errors_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2), stderr=["one bad frame\n"]))
    assert film.get().source is AudioSource.CENTRE


@pytest.mark.parametrize(
    "error",
    [
        ToolFailed(1, "ffmpeg", None),
        ToolTimedOut("read", 3600.0),
        ToolOutputError("read", "stdout", "reader thread crashed"),
    ],
    ids=["failed", "timed-out", "output"],
)
def test_ffmpeg_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, FakeTools(read_raises=error))
    with pytest.raises(SpeechFailed):
        film.get()
    assert not fake.work_dirs[0].exists()
    assert film.cache_folder() == []
    assert fake.detections == []
    assert "the disk went away" in caplog.text


@pytest.mark.parametrize(
    "make",
    [
        lambda: FakeTools(detect_raises=ToolFailed(1, "detector", None)),
        lambda: FakeTools(detect_raises=ToolTimedOut("detect", 1800.0)),
        lambda: FakeTools(None),
        lambda: FakeTools(np.zeros(FULL, dtype=np.float32)),
        lambda: FakeTools(np.zeros((2, FULL), dtype=np.bool_)),
    ],
    ids=["failed", "timed-out", "no-output", "wrong-dtype", "wrong-shape"],
)
def test_detector_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Callable[[], FakeTools]
) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, make())
    with pytest.raises(SpeechFailed):
        film.get()
    assert not fake.work_dirs[0].exists()
    assert film.cache_folder() == []


def test_a_result_that_is_not_an_array_file_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    fake = FakeTools()

    def run(cmd: Sequence[str], **kwargs: Any) -> ToolResult:
        if list(cmd)[: len(detector_command())] != detector_command():
            return fake(cmd, **kwargs)
        Path(cmd[-1]).write_bytes(b"PK\x03\x04 not an array")
        return ToolResult(returncode=0, stdout="", stderr_tail="")

    monkeypatch.setattr(speech, "run_tool", run)
    with pytest.raises(SpeechFailed):
        film.get()


@pytest.mark.parametrize("step", ["read_raises", "detect_raises"])
def test_missing_ffmpeg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    film = Film(tmp_path)
    fake = FakeTools()
    setattr(fake, step, ToolNotFound("ffmpeg", "executable does not exist"))
    patch_run(monkeypatch, fake)
    with pytest.raises(ToolNotFound):
        film.get()


# --- the claimed duration --------------------------------------------------------------------


@pytest.mark.parametrize("duration_s", [12 * 3600 + 1, 1e12])
def test_a_claimed_duration_over_the_limit_cannot_be_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duration_s: float
) -> None:
    # A damaged or crafted header: were room asked for it, the full drive would stop the job.
    film = Film(tmp_path)
    film.info = replace(film.info, duration_s=duration_s)
    fake = patch_run(monkeypatch, FakeTools())
    free_space(monkeypatch, lambda: 0)
    with pytest.raises(SpeechUnusable, match="12-hour limit"):
        film.get()
    assert fake.reads == [] and fake.detections == []
    assert film.cache_folder() == []


def test_a_duration_of_exactly_the_limit_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    film.info = replace(film.info, duration_s=12 * 3600.0)
    patch_run(monkeypatch, FakeTools(talk(0.2, 12 * 3600 * 100)))
    free_space(monkeypatch, lambda: 10**13)
    assert film.get().source is AudioSource.CENTRE


# --- the room on the cache drive -----------------------------------------------------------


def test_no_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, FakeTools())
    free_space(monkeypatch, lambda: NEEDED - 1)
    with pytest.raises(OSError) as raised:
        film.get()
    assert raised.value.errno == errno.ENOSPC
    assert fake.reads == []


def test_just_enough_room(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2)))
    free_space(monkeypatch, lambda: NEEDED)
    assert film.get().source is AudioSource.CENTRE


@pytest.mark.parametrize(
    "make",
    [
        lambda: FakeTools(read_raises=ToolFailed(1, "ffmpeg", None)),
        lambda: FakeTools(detect_raises=ToolFailed(1, "detector", None)),
        lambda: FakeTools(talk(0.2, 100), stderr=["Error writing trailer\n"]),
    ],
    ids=["read", "detection", "short-read-with-errors"],
)
def test_disk_filled_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Callable[[], FakeTools]
) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, make())
    free_space(monkeypatch, lambda: 0 if fake.reads else NEEDED)
    with pytest.raises(OSError) as raised:
        film.get()
    assert raised.value.errno == errno.ENOSPC
    assert not fake.work_dirs[0].exists()


def test_our_own_half_written_wav_does_not_count_as_a_full_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, FakeTools(read_raises=ToolFailed(1, "ffmpeg", None)))

    def free() -> int:
        written = sum(p.stat().st_size for p in film.cache_file.parent.rglob("*.wav"))
        return NEEDED - written

    free_space(monkeypatch, free)
    with pytest.raises(SpeechFailed):
        film.get()
    assert fake.reads


def test_an_unwritable_cache_folder_is_an_os_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    film.cache_file.parent.write_bytes(b"a file where the folder should be")
    fake = patch_run(monkeypatch, FakeTools())
    with pytest.raises(OSError):
        film.get()
    assert fake.reads == []


# --- the cache -----------------------------------------------------------------------------


def test_saved_and_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    fake = patch_run(monkeypatch, FakeTools(talk(0.2, 9_999)))
    first = film.get()
    second = film.get()
    assert len(fake.reads) == 1
    assert second.source is first.source is AudioSource.CENTRE
    assert second.speech.dtype == np.bool_
    assert np.array_equal(first.speech, second.speech)


def test_a_cached_result_needs_no_audio_and_no_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path, audio=False)
    save_speech(film.cache_file, SpeechData(talk(0.2), AudioSource.DOWNMIX))
    free_space(monkeypatch, lambda: 0)
    assert film.get().source is AudioSource.DOWNMIX


@pytest.mark.parametrize(
    "stale",
    [talk(0.2, 9_799), talk(0.009), talk(0.0, 0)],
    ids=["too-short", "too-little-speech", "empty"],
)
def test_cached_data_that_is_not_usable_for_the_film_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale: npt.NDArray[np.bool_]
) -> None:
    film = Film(tmp_path)
    save_speech(film.cache_file, SpeechData(stale, AudioSource.CENTRE))
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    assert np.array_equal(film.get().speech, talk(0.2))
    assert len(fake.reads) == 1
    saved = load_speech(film.cache_file)
    assert saved is not None and np.array_equal(saved.speech, talk(0.2))


@pytest.mark.parametrize(
    "cached", [talk(0.2, 9_800), talk(0.01)], ids=["98%-coverage", "1%-speech"]
)
def test_cached_data_at_the_limit_of_usable_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: npt.NDArray[np.bool_]
) -> None:
    film = Film(tmp_path)
    save_speech(film.cache_file, SpeechData(cached, AudioSource.CENTRE))
    fake = patch_run(monkeypatch, FakeTools())
    assert np.array_equal(film.get().speech, cached)
    assert fake.reads == []


def test_the_cache_is_only_read_from_a_regular_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "x-speech.npz"
    path.write_bytes(npz())
    asked: list[bool] = []

    def reader(path: Path, max_bytes: int, *, regular_only: bool = False) -> bytes | None:
        asked.append(regular_only)
        return path.read_bytes()

    monkeypatch.setattr(speech, "read_bytes_capped", reader)
    assert load_speech(path) is not None
    assert asked == [True]


def test_a_fifo_in_place_of_the_cache_file_is_none(tmp_path: Path) -> None:
    path = tmp_path / "x-speech.npz"
    assert call_beside_a_fifo(path, lambda: load_speech(path)) is None


def test_the_cache_holds_packed_bits(tmp_path: Path) -> None:
    path = tmp_path / "new" / "x-speech.npz"
    save_speech(path, SpeechData(talk(0.5, 11), AudioSource.CENTRE))
    with np.load(path, allow_pickle=False) as data:
        assert sorted(data.files) == ["bits", "frames", "source", "version"]
        assert (int(data["version"]), int(data["frames"])) == (1, 11)
        assert data["bits"].tolist() == [0b11111100, 0]
        assert str(data["source"]) == "centre"


def npz(**changes: Any) -> bytes:
    """The bytes of a cache file for 100 values, with *changes* to its arrays."""
    fields: dict[str, Any] = {
        "version": 1,
        "frames": 100,
        "bits": np.packbits(talk(0.2, 100)),
        "source": "centre",
    }
    fields.update(changes)
    buffer = io.BytesIO()
    np.savez(buffer, **{name: value for name, value in fields.items() if value is not None})
    return buffer.getvalue()


def npy() -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, talk(0.2, 100))
    return buffer.getvalue()


def zip_of_plain_files() -> bytes:
    """A sound zip with the right names, whose members are not arrays."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in ("version", "frames", "bits", "source"):
            archive.writestr(f"{name}.npy", b"not an array")
    return buffer.getvalue()


def npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
    """A .npy file that declares *shape* of *descr* and holds none of it."""
    buffer = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buffer, {"descr": descr, "fortran_order": False, "shape": shape}
    )
    return buffer.getvalue()


def raw_npy(header: str) -> bytes:
    """A .npy file with *header* as its header text, whatever that says."""
    text = header.encode("latin1") + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text


def forged(member: str, content: bytes) -> bytes:
    """A good cache file with the member *member* replaced by *content*."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(npz())) as good, zipfile.ZipFile(buffer, "w") as archive:
        for name in good.namelist():
            archive.writestr(name, content if name == f"{member}.npy" else good.read(name))
    return buffer.getvalue()


def with_declared_size(data: bytes, member: str, size: int) -> bytes:
    """*data* with its central directory claiming that *member* is *size* bytes long."""
    patched = bytearray(data)
    record = patched.rindex(f"{member}.npy".encode()) - 46  # the directory comes last
    assert patched[record : record + 4] == b"PK\x01\x02"
    patched[record + 20 : record + 28] = struct.pack("<II", size, size)
    return bytes(patched)


def compressed(bits: npt.NDArray[Any]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, version=1, frames=100, bits=bits, source="centre")
    return buffer.getvalue()


# Cache files that are small on disk but ask the reader for far more memory, or that carry a
# header numpy's parser trips over.
LARGE = 200_000_000
FORGED = {
    "large-bits": forged("bits", npy_header("|u1", (LARGE,))),
    "32-tib-of-bits": forged("bits", npy_header("|u1", (2**45,))),
    "large-bits-and-a-lying-size": with_declared_size(
        forged("bits", npy_header("|u1", (LARGE,))), "bits", LARGE + 128
    ),
    "bits-of-no-size": forged("bits", npy_header("<U0", (2**45,))),
    "large-version": forged("version", npy_header("<i8", (2**45,))),
    "large-frames": forged("frames", npy_header("<i8", (2**45,))),
    "large-source": forged("source", npy_header("<U50000000", ())),
    "other-header-version": forged("bits", b"\x93NUMPY\x02\x00" + bytes(8)),
    "compressed": compressed(np.packbits(talk(0.2, 100))),
    "compression-bomb": compressed(np.zeros(20_000_000, dtype=np.uint8)),
    "unfinished-header": forged("bits", raw_npy("{'descr': (")),
    "unhashable-header": forged("bits", raw_npy("{[]: 1}")),
}


BAD_CACHES = {
    "garbage": b"not a cache file at all",
    "not-arrays": zip_of_plain_files(),
    "forged-header": FORGED["32-tib-of-bits"],
    "empty": b"",
    "truncated": npz()[:-40],
    "a-bare-array": npy(),
    "other-version": npz(version=2),
    "version-not-a-number": npz(version="1"),
    "missing-field": npz(bits=None),
    "too-few-bits": npz(frames=101 + 8),
    "too-many-bits": npz(frames=90),
    "negative-frames": npz(frames=-1),
    "frames-not-a-number": npz(frames=[100, 100]),
    "wrong-bit-type": npz(bits=np.zeros(13, dtype=np.int64)),
    "unknown-source": npz(source="left"),
    "pickled": npz(bits=np.array([{"a": 1}], dtype=object)),
    "oversize": npz(padding=np.zeros(speech.MAX_CACHE_BYTES, dtype=np.uint8)),
}


def test_the_hand_made_cache_file_is_a_good_one(tmp_path: Path) -> None:
    # So that each bad one below is rejected for its change alone.
    path = tmp_path / "x-speech.npz"
    path.write_bytes(npz())
    data = load_speech(path)
    assert data is not None
    assert np.array_equal(data.speech, talk(0.2, 100))


@pytest.mark.parametrize("bad", BAD_CACHES.values(), ids=BAD_CACHES.keys())
def test_bad_cache_is_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad: bytes
) -> None:
    film = Film(tmp_path)
    film.cache_file.parent.mkdir()
    film.cache_file.write_bytes(bad)
    assert load_speech(film.cache_file) is None
    fake = patch_run(monkeypatch, FakeTools(talk(0.2)))
    film.get()
    assert len(fake.reads) == 1
    saved = load_speech(film.cache_file)
    assert saved is not None and np.array_equal(saved.speech, talk(0.2))


def load_traced(path: Path) -> tuple[SpeechData | None, int]:
    """What `load_speech` gives for *path*, and the most memory it held while at it."""
    tracemalloc.start()
    try:
        data = load_speech(path)
        return data, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


#: Above what a good read needs: the capped read alone asks for MAX_CACHE_BYTES.
LITTLE_MEMORY = 10_000_000


@pytest.mark.parametrize("bad", FORGED.values(), ids=FORGED.keys())
def test_a_forged_cache_file_is_none_and_costs_little_memory(tmp_path: Path, bad: bytes) -> None:
    path = tmp_path / "x-speech.npz"
    path.write_bytes(bad)
    data, peak = load_traced(path)
    assert data is None
    assert peak < LITTLE_MEMORY


def test_only_the_checked_archive_is_read(tmp_path: Path) -> None:
    # numpy would take this for a bare array (it goes by the first bytes) and allocate what the
    # header says; `zipfile` takes it for an archive with something before it.
    path = tmp_path / "x-speech.npz"
    path.write_bytes(npy_header("|u1", (LARGE,)) + npz())
    data, peak = load_traced(path)
    assert data is not None and np.array_equal(data.speech, talk(0.2, 100))
    assert peak < LITTLE_MEMORY


def test_a_damaged_byte_anywhere_never_raises(tmp_path: Path) -> None:
    path = tmp_path / "x-speech.npz"
    good = npz()
    for position in range(len(good)):
        damaged = bytearray(good)
        damaged[position] ^= 0xFF
        path.write_bytes(bytes(damaged))
        load_speech(path)  # None, or data the damage did not reach


def test_a_missing_cache_file_is_none(tmp_path: Path) -> None:
    assert load_speech(tmp_path / "nothing.npz") is None


def test_nothing_left_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2)))
    film.get()
    assert film.cache_folder() == [film.cache_file.name]
    assert [p.name for p in film.media.parent.iterdir()] == [film.media.name]


def test_a_killed_read_leaves_a_folder_the_sweep_removes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = Film(tmp_path)
    patch_run(monkeypatch, FakeTools(talk(0.2)))
    with monkeypatch.context() as killed:
        killed.setattr(shutil, "rmtree", lambda *args, **kwargs: None)
        film.get()
    assert sweep_align_workdirs(film.cache_file.parent) == 1


# --- real ffmpeg ---------------------------------------------------------------------------


def real_ffmpeg_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inputs: Sequence[str],
    tamper: Callable[[Path], None] | None = None,
) -> tuple[SpeechData, Path, str]:
    """Generate a file with *inputs*, run `get_speech` on it with the real ffmpeg and a fake
    detector, and give back the result, the WAV the detector was handed and what ffmpeg printed.
    *tamper* may change the generated file before it is probed.
    """
    tools = locate_tools()
    media = tmp_path / "library" / "clip.mkv"
    media.parent.mkdir()
    reporter = RecordingReporter()
    run_tool(
        [str(tools.ffmpeg), "-nostdin", "-v", "error", "-y", *inputs, str(media)],
        label="generate",
        reporter=reporter,
    )
    if tamper is not None:
        tamper(media)
    info = probe(media, tools, reporter)
    aside = tmp_path / "heard.wav"
    printed: list[str] = []

    def run(cmd: Sequence[str], **kwargs: Any) -> ToolResult:
        if cmd[0] == str(tools.ffmpeg):
            result = run_tool(cmd, **kwargs)
            printed.append(result.stderr_tail)
            return result
        shutil.copyfile(cmd[-2], aside)
        with open(cmd[-1], "wb") as out:
            np.save(out, talk(0.2, round(info.duration_s * 100)))
        return ToolResult(returncode=0, stdout="", stderr_tail="")

    monkeypatch.setattr(speech, "run_tool", run)
    cache_file = tmp_path / "cache" / "x-speech.npz"
    data = get_speech(tools, info, cache_file, make_settings(tmp_path), reporter)
    return data, aside, "".join(printed)


def read_wav(path: Path) -> npt.NDArray[np.float64]:
    """The samples of a 16 kHz mono 16-bit plain PCM WAV, in -1 to 1."""
    header = path.read_bytes()[:36]
    # Format tag 1 is plain PCM. Python 3.11's `wave` rejects the "extensible" tag that ffmpeg
    # writes for some layouts, and a newer Python running this test would not notice.
    assert header[12:16] == b"fmt "
    assert struct.unpack("<H", header[20:22]) == (1,)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16_000, 2)
        frames = wav.readframes(wav.getnframes())
    return np.frombuffer(frames, dtype="<i2") / 32768.0


def loudness(samples: npt.NDArray[np.float64], start_s: float, end_s: float) -> float:
    part = samples[int(start_s * 16_000) : int(end_s * 16_000)]
    return float(np.sqrt(np.mean(part**2)))


def timeline_diagnosis(media: Path, samples: npt.NDArray[np.float64]) -> str:  # DIAGNOSTIC
    tools = locate_tools()
    probed = subprocess.run(  # noqa: S603
        [
            str(tools.ffprobe),
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
            str(media),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    times = [float(x) for x in probed.stdout.split() if x.replace(".", "", 1).isdigit()]
    jumps = [(a, b) for a, b in itertools.pairwise(times) if b - a > 1.0]
    version = subprocess.run(  # noqa: S603
        [str(tools.ffmpeg), "-version"], capture_output=True, text=True, check=False
    ).stdout.splitlines()[0]
    profile = [round(loudness(samples, s, s + 1), 3) for s in range(30)]
    return f"{version}\npackets {len(times)} first {times[:2]} jumps {jumps}\nloudness {profile}"


@pytest.mark.integration
def test_the_wav_keeps_the_video_timeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Audio that starts 5 s late and has a 5 s hole: silent at 0-5 s and 15-20 s of the video.
    # Uncompressed audio, because an encoder with a fixed frame size (ac3) lets some ffmpeg
    # versions (Ubuntu's 6.x) join the frames either side of the hole and close it.
    data, heard, printed = real_ffmpeg_read(
        tmp_path,
        monkeypatch,
        [
            "-f", "lavfi", "-i", "color=c=black:s=160x120:r=10:d=30",
            "-itsoffset", "5",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=25",
            "-map", "0:v", "-map", "1:a",
            "-af", "aselect='not(between(t,15,20))'",
            "-c:v", "mpeg4", "-c:a", "pcm_s16le",
        ],
    )  # fmt: skip
    assert data.source is AudioSource.DOWNMIX
    assert printed == ""  # anything printed would make a failed check look like a failed read
    samples = read_wav(heard)
    assert len(samples) / 16_000 == pytest.approx(30.0, abs=0.1)
    print(timeline_diagnosis(tmp_path / "library" / "clip.mkv", samples))  # DIAGNOSTIC, remove
    for start, end in ((1, 4), (16, 19)):
        assert loudness(samples, start, end) < 0.001
    for start, end in ((8, 13), (22, 28)):
        assert loudness(samples, start, end) > 0.05


@pytest.mark.integration
def test_the_centre_channel_is_read_as_plain_pcm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5.1 (FL FR FC LFE BL BR): the centre sounds in the first half, front left in the second.
    tone = "0.5*sin(2*PI*440*t)"
    source = rf"aevalsrc={tone}*gte(t\,3)|0|{tone}*lt(t\,3)|0|0|0:c=5.1:s=48000:d=6"
    data, heard, printed = real_ffmpeg_read(
        tmp_path, monkeypatch, ["-f", "lavfi", "-i", source, "-c:a", "ac3"]
    )
    assert data.source is AudioSource.CENTRE
    assert printed == ""
    samples = read_wav(heard)
    assert len(samples) / 16_000 == pytest.approx(6.0, abs=0.1)
    assert loudness(samples, 0.5, 2.5) > 0.2
    assert loudness(samples, 3.5, 5.5) < 0.01


def claim_ten_seconds(media: Path) -> None:
    """Overwrite the duration in the header of the Matroska file *media*."""
    data = bytearray(media.read_bytes())
    at = data.index(b"\x44\x89\x88") + 3  # the Duration element: its id, then 8 bytes
    data[at : at + 8] = struct.pack(">d", 10_000.0)  # in milliseconds
    media.write_bytes(bytes(data))


@pytest.mark.integration
def test_a_timestamp_jump_cannot_make_the_wav_outgrow_the_claimed_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 10 s of audio with a 600 s jump half way, which `aresample` fills with silence, in a file
    # that says it is 10 s long: the room check budgets for those 10 s.
    data, heard, _ = real_ffmpeg_read(
        tmp_path,
        monkeypatch,
        [
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10",
            "-af", "asetpts='if(gte(T,5),PTS+600/TB,PTS)'",
            "-ac", "2", "-c:a", "ac3",
        ],
        tamper=claim_ten_seconds,
    )  # fmt: skip
    assert len(data.speech) == 1_000  # ten seconds were claimed
    assert len(read_wav(heard)) / 16_000 == pytest.approx(10 * 1.02 + 5, abs=0.1)


# --- the start-up probe of the detector ----------------------------------------------------------


class ProbeRun:
    def __init__(self, outcome: tuple[int, str] | BaseException = (0, "")) -> None:
        self.outcome = outcome
        self.calls: list[tuple[list[str], dict[str, str]]] = []

    def __call__(self, cmd: Sequence[str], env: Mapping[str, str]) -> tuple[int, str]:
        self.calls.append((list(cmd), dict(env)))
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


def test_the_probe_only_loads_the_model() -> None:
    run = ProbeRun()
    assert probe_detector(run, {"PATH": "p"}).ok is True
    assert [cmd for cmd, _ in run.calls] == [[*detector_command(), "--check"]]


def test_the_probe_child_gets_the_environment_the_detector_gets() -> None:
    run = ProbeRun()
    environ = {
        "PATH": "p",
        "HF_HUB_OFFLINE": "0",
        "VC_OPENSUBTITLES_PASSWORD": "pw",
        "SOME_SERVICE_TOKEN": "t",
    }
    probe_detector(run, environ)
    ((_, env),) = run.calls
    assert env == {"PATH": "p", "HF_HUB_OFFLINE": "1", "ORT_DISABLE_TELEMETRY": "1"}


def test_the_probe_reports_why_the_detector_does_not_load() -> None:
    result = probe_detector(ProbeRun((1, "ImportError: no onnxruntime\n")), {})
    assert result.ok is False
    assert result.timed_out is False
    assert result.detail == "ImportError: no onnxruntime"


def test_the_probe_reports_the_last_line_of_a_traceback() -> None:
    # A crash before `main` prints a traceback: its last line names the error.
    output = """\
Traceback (most recent call last):
  File "vad_worker.py", line 1, in <module>
    import numpy
ModuleNotFoundError: No module named 'numpy'

"""
    result = probe_detector(ProbeRun((1, output)), {})
    assert result.detail == "ModuleNotFoundError: No module named 'numpy'"


def test_the_probe_names_the_exit_code_of_a_silent_failure() -> None:
    assert probe_detector(ProbeRun((3, "   ")), {}).detail == "exit 3"


def test_the_probe_gives_the_model_a_minute_to_load() -> None:
    assert speech.DETECTOR_PROBE_TIMEOUT_S == 60.0
    timeout = subprocess.TimeoutExpired([*detector_command(), "--check"], 60)
    result = probe_detector(ProbeRun(timeout), {})
    assert result.ok is False
    assert result.timed_out is True
    assert result.detail == "did not answer within 60 s"


def test_the_default_probe_runs_in_a_fresh_empty_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_run(cmd: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        seen["content"] = list(Path(kwargs["cwd"]).iterdir())
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert probe_detector().ok is True
    assert seen["timeout"] == 60.0
    assert seen["env"]["HF_HUB_OFFLINE"] == "1"
    assert seen["env"]["ORT_DISABLE_TELEMETRY"] == "1"
    assert seen["content"] == []
    assert Path(seen["cwd"]) != Path.cwd()
    assert not Path(seen["cwd"]).exists()  # removed afterwards


@pytest.mark.integration
def test_the_real_detector_loads_even_beside_planted_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("numpy.py", "onnxruntime.py"):
        (tmp_path / name).write_text("raise SystemExit(7)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = probe_detector()
    assert result.ok is True, result.detail
