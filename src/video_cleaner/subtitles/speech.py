"""Obtaining a film's speech data: where in the film someone is speaking.

ffmpeg writes the first audio stream (the front centre channel when there is one, where the
dialogue is) to a 16 kHz mono WAV, and the detector (`vad_worker`, a process of its own) listens
to it. A usable result is kept in the subtitle cache, so a film's audio is read once.

The film and the cache file are untrusted: what ffprobe says the duration is bounds both the room
asked for and the WAV written, and cached data must pass the same rule as fresh data.

The video is only read; the WAV goes to a work folder beside the cache file and is removed.
Two failures are kept apart. `SpeechUnusable` says this film cannot be checked, ever: it has no
audio, claims to be longer than `MAX_FILM_S`, or a read without a single complaint gave too
little. `SpeechFailed` says reading or detecting went wrong this time. A full or unwritable cache
drive is neither, but an `OSError`, and a missing program raises `ToolNotFound`, like everywhere
else.
"""

from __future__ import annotations

import errno
import io
import logging
import math
import shutil
import sys
import zipfile
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from video_cleaner.atomicio import read_bytes_capped, write_bytes_atomic
from video_cleaner.cmdline import flatten
from video_cleaner.config import Settings
from video_cleaner.logging_setup import printable
from video_cleaner.probe import MediaInfo
from video_cleaner.progress import Reporter, parse_ffmpeg_progress
from video_cleaner.subtitles.align import (
    ProbeResult,
    ProbeRunner,
    log_excerpt,
    probe_command,
    read_log,
    work_folder,
)
from video_cleaner.subtitles.models import AudioSource, SpeechData
from video_cleaner.subtitles.timing import FRAMES_PER_S
from video_cleaner.tools import (
    ToolFailed,
    ToolOutputError,
    Tools,
    ToolTimedOut,
    filtered_environ,
    run_tool,
)

_log = logging.getLogger("video_cleaner.subtitles.speech")

#: Data covering less of the film's duration than this is a short read.
MIN_COVERAGE = 0.98
#: Less speech than this cannot be checked against; on the centre channel it means the dialogue
#: is somewhere else, and the downmix is read instead.
MIN_SPEECH_SHARE = 0.01
#: The size of one second of the WAV, and the room to spare beyond a film's worth of it.
BYTES_PER_S = 32_000
SPACE_MARGIN_BYTES = 200_000_000
#: A file that claims to be longer is damaged or crafted: no room is asked for it.
MAX_FILM_S = 12 * 3600
#: The WAV is cut off at this share of the claimed duration plus these seconds, because a jump in
#: the timestamps is filled with silence, however long it is.
WAV_LIMIT_SHARE = 1.02
WAV_LIMIT_EXTRA_S = 5.0
#: The read may go over the network and takes the whole file: it gets an hour, or as long as
#: the file takes at `MIN_READ_BYTES_PER_S` when that is longer.
READ_TIMEOUT_S = 3600.0
MIN_READ_BYTES_PER_S = 5_000_000
DETECT_TIMEOUT_S = 1800.0
#: How long the `--check` probe may take; it only loads the model.
DETECTOR_PROBE_TIMEOUT_S = 60.0
#: Of the cache file. It covers the model, the threshold, the resampling and the filter chains:
#: a change to any of them needs a new number, so that saved data is made again.
SPEECH_VERSION = 1
#: A larger cache file is not ours: this holds more than 80 hours.
MAX_CACHE_BYTES = 4_000_000

#: ffmpeg's names for the layouts with a front centre among other channels. A mono track is not
#: one of them: it is the whole mix, not a dialogue channel.
CENTRE_LAYOUTS = frozenset(
    {
        "3.0",
        "4.0",
        "3.1",
        "5.0",
        "5.0(side)",
        "4.1",
        "5.1",
        "5.1(side)",
        "6.0",
        "3.1.2",
        "hexagonal",
        "6.1",
        "6.1(back)",
        "7.0",
        "7.0(front)",
        "7.1",
        "7.1(wide)",
        "7.1(wide-side)",
        "5.1.2",
        "5.1.2(back)",
        "octagonal",
        "5.1.4",
        "7.1.2",
        "7.1.4",
        "7.2.3",
        "9.1.4",
        "9.1.6",
        "hexadecagonal",
        "22.2",
    }
)

# The thresholds of the timing check were measured on the output of exactly these filters.
# `aresample` keeps the video's timeline: audio that starts late or has a hole gets silence.
_FILTERS = {
    AudioSource.CENTRE: "pan=mono|c0=FC,aresample=async=1:first_pts=0",
    AudioSource.DOWNMIX: "aresample=async=1:first_pts=0,aformat=channel_layouts=mono",
}
_LABEL_CHARS = 200
#: The arrays of a cache file.
_FIELDS = ("version", "frames", "bits", "source")
#: The most the text of `source` may declare ("downmix" takes 28 bytes).
_MAX_SOURCE_BYTES = 64


class SpeechUnusable(Exception):
    """The film's audio cannot be used to check a subtitle's timing; trying again will not help.

    The message is safe to log or show (no paths).
    """


class SpeechFailed(Exception):
    """Reading the audio or detecting speech in it failed; it may work another time.

    The message is safe to log or show (no paths).
    """


def audio_source(layout: str) -> AudioSource:
    """What to listen to in a stream with the channel layout *layout* (ffprobe's name)."""
    return AudioSource.CENTRE if layout in CENTRE_LAYOUTS else AudioSource.DOWNMIX


def detector_command() -> list[str]:
    """The interpreter and arguments that start the speech detector; its own arguments follow."""
    return flatten(
        # This interpreter, so the detector is the one installed with the tool.
        (sys.executable,),
        # Keep the current folder off the import path (a planted module there is never imported).
        ("-P",),
        ("-m", "video_cleaner.subtitles.vad_worker"),
    )


def detector_environ(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The detector's environment: `filtered_environ` of *environ*, and told to stay offline."""
    # The detector uses no network: neither the model's library nor its runtime may try.
    return {**filtered_environ(environ), "HF_HUB_OFFLINE": "1", "ORT_DISABLE_TELEMETRY": "1"}


def probe_detector(
    run: ProbeRunner | None = None, environ: Mapping[str, str] | None = None
) -> ProbeResult:
    """Start the detector with ``--check`` (it loads the model) and say whether it could.

    A broken install would otherwise only show after a film's audio had been read. The child gets
    the environment of a real detection. *run* is replaceable for tests.
    """
    cmd = [*detector_command(), "--check"]
    return probe_command(
        cmd, run, detector_environ(environ), DETECTOR_PROBE_TIMEOUT_S, last_line=True
    )


def save_speech(path: Path, data: SpeechData) -> None:
    """Write *data* to the cache file *path*, atomically."""
    buffer = io.BytesIO()
    np.savez(
        buffer,
        version=np.int64(SPEECH_VERSION),
        frames=np.int64(len(data.speech)),
        bits=np.packbits(data.speech),
        source=np.str_(data.source.value),
    )
    write_bytes_atomic(path, buffer.getvalue())


def _member(archive: zipfile.ZipFile, name: str) -> npt.NDArray[Any]:
    """The array *name* of a cache file; `ValueError` unless its header is one we would write.

    numpy allocates whatever a header declares before it reads any data, so the type and shape
    are checked, against the bytes that are really there, before the array is built.
    """
    data = archive.read(f"{name}.npy")
    stream = io.BytesIO(data)
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError("not an array file of the version we write")
    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    if name == "bits":
        fits = dtype == np.uint8 and len(shape) == 1 and 0 <= shape[0] <= len(data) - stream.tell()
    elif name == "source":
        fits = shape == () and dtype.kind == "U" and 0 < dtype.itemsize <= _MAX_SOURCE_BYTES
    else:
        fits = shape == () and dtype.kind == "i"
    if not fits:
        raise ValueError(f"unexpected type or shape of {name}")
    array: npt.NDArray[Any] = np.load(io.BytesIO(data), allow_pickle=False)
    return array


def _parse_speech(raw: bytes) -> SpeechData | None:
    # Not `np.load` on the whole file: it picks the format by the first bytes, so what it reads
    # need not be what was checked.
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if sorted(m.filename for m in members) != sorted(f"{n}.npy" for n in _FIELDS):
            return None
        # We write them uncompressed, so a member is never larger than the file.
        if any(m.compress_type != zipfile.ZIP_STORED for m in members):
            return None
        version, frames, bits, source = (_member(archive, name) for name in _FIELDS)
    count = int(frames)
    if int(version) != SPEECH_VERSION or count < 0 or len(bits) != (count + 7) // 8:
        return None
    speech = np.unpackbits(bits, count=count).astype(np.bool_)
    return SpeechData(speech, AudioSource(str(source)))


def load_speech(path: Path) -> SpeechData | None:
    """The speech data in the cache file *path*, or None if there is none that can be used."""
    try:
        # A FIFO or a link put there would otherwise be waited on or followed.
        raw = read_bytes_capped(path, MAX_CACHE_BYTES, regular_only=True)
        return None if raw is None else _parse_speech(raw)
    # Whatever is wrong with the file, the audio is read again. `zipfile` and numpy's header
    # parser raise many kinds of error for damaged bytes (`TokenError` and `TypeError` among them).
    except Exception:
        return None


def _require_room(folder: Path, needed: int) -> None:
    """Raise `OSError` (no space) unless *folder*'s drive has *needed* bytes free."""
    free = shutil.disk_usage(folder).free
    if free < needed:
        raise OSError(
            errno.ENOSPC,
            f"not enough room to read the audio: {needed // 10**6} MB needed, "
            f"{free // 10**6} MB free",
            str(folder),
        )


def _read_audio(
    tools: Tools,
    info: MediaInfo,
    source: AudioSource,
    wav: Path,
    settings: Settings,
    reporter: Reporter,
) -> bool:
    """Write the audio of *info* to *wav*; True if ffmpeg complained although it succeeded.

    Raises `ToolFailed`, `ToolTimedOut` or `ToolOutputError` when it did not succeed.
    """
    cmd = [
        str(tools.ffmpeg),
        *flatten(
            # Errors only, so that anything printed is a complaint.
            ("-v", "error"),
            # Never read the keyboard: ffmpeg would wait for input in a batch run.
            ("-nostdin",),
            ("-y",),
            # Machine-readable progress on stdout.
            ("-progress", "pipe:1"),
            ("-i", str(info.path)),
            # The first audio stream.
            ("-map", "0:a:0"),
            ("-af", _FILTERS[source]),
            # What the detector takes: 16 kHz, 16-bit (the filters made it mono).
            ("-ar", "16000"),
            ("-c:a", "pcm_s16le"),
            # Never much more audio than the room check budgeted for.
            ("-t", f"{info.duration_s * WAV_LIMIT_SHARE + WAV_LIMIT_EXTRA_S:.3f}"),
            (str(wav),),
        ),
    ]
    label = f"read audio ({source}) of {printable(info.path.name, _LABEL_CHARS)}"
    log_path = wav.with_suffix(".ffmpeg.log")
    reporter.stage(label)
    try:
        result = run_tool(
            cmd,
            label=label,
            reporter=reporter,
            heartbeat_s=settings.heartbeat_s,
            parser=partial(parse_ffmpeg_progress, duration_s=info.duration_s),
            stderr_log=log_path,
            timeout_s=max(READ_TIMEOUT_S, info.size / MIN_READ_BYTES_PER_S),
            check=True,
        )
    except (ToolFailed, ToolTimedOut, ToolOutputError):
        log_excerpt(_log, label, "ffmpeg", read_log(log_path, ""))
        raise
    log_excerpt(_log, label, "ffmpeg", result.stderr_tail)
    return bool(result.stderr_tail.strip())


def _detect(
    info: MediaInfo, wav: Path, settings: Settings, reporter: Reporter
) -> npt.NDArray[np.bool_]:
    """Run the detector on *wav*. Raises `SpeechFailed` if it gave no speech data."""
    out = wav.with_suffix(".npy")
    log_path = wav.with_suffix(".detector.log")
    label = f"detect speech in {printable(info.path.name, _LABEL_CHARS)}"
    reporter.stage(label)
    try:
        run_tool(
            [*detector_command(), str(wav), str(out)],
            label=label,
            reporter=reporter,
            heartbeat_s=settings.heartbeat_s,
            stderr_log=log_path,
            cwd=wav.parent,
            env=detector_environ(),
            timeout_s=DETECT_TIMEOUT_S,
            check=True,
        )
    except (ToolFailed, ToolTimedOut, ToolOutputError) as exc:
        log_excerpt(_log, label, "the speech detector", read_log(log_path, ""))
        raise SpeechFailed(f"speech detection failed ({type(exc).__name__})") from exc
    try:
        speech = np.load(io.BytesIO(out.read_bytes()), allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise SpeechFailed("the speech detector wrote no readable result") from exc
    if not isinstance(speech, np.ndarray) or speech.dtype != np.bool_ or speech.ndim != 1:
        raise SpeechFailed("the speech detector's result is not speech data")
    return speech


def _listen(
    tools: Tools,
    info: MediaInfo,
    source: AudioSource,
    work: Path,
    needed: int,
    settings: Settings,
    reporter: Reporter,
) -> tuple[npt.NDArray[np.bool_], bool]:
    """Read *source* and detect speech in it: (the speech, whether ffmpeg complained).

    The WAV is removed again. When either step fails and the drive no longer has the *needed*
    room (without our WAV), that is the failure: `OSError`, otherwise `SpeechFailed`.
    """
    wav = work / f"{source}.wav"
    try:
        complained = _read_audio(tools, info, source, wav, settings, reporter)
        speech = _detect(info, wav, settings, reporter)
    except (ToolFailed, ToolTimedOut, ToolOutputError, SpeechFailed) as exc:
        wav.unlink(missing_ok=True)
        _require_room(work, needed)
        if isinstance(exc, SpeechFailed):
            raise
        raise SpeechFailed(f"reading the audio failed ({type(exc).__name__})") from exc
    wav.unlink(missing_ok=True)
    return speech, complained


def _speech_share(speech: npt.NDArray[np.bool_]) -> float:
    return float(speech.mean()) if speech.size else 0.0


def _shortfall(info: MediaInfo, data: SpeechData) -> str:
    """Why *data* cannot be used for *info*, or "" if it can. Both measures are logged."""
    coverage = len(data.speech) / FRAMES_PER_S / info.duration_s
    share = _speech_share(data.speech)
    _log.info(
        "%s: speech data (%s) covers %.2f%% of the film, with speech in %.2f%%",
        printable(info.path.name, _LABEL_CHARS),
        data.source,
        coverage * 100,
        share * 100,
    )
    if coverage < MIN_COVERAGE:
        return f"the audio covers only {coverage:.2%} of the film ({MIN_COVERAGE:.0%} needed)"
    if share < MIN_SPEECH_SHARE:
        return f"speech in only {share:.2%} of the film ({MIN_SPEECH_SHARE:.0%} needed)"
    return ""


def get_speech(
    tools: Tools, info: MediaInfo, cache_file: Path, settings: Settings, reporter: Reporter
) -> SpeechData:
    """The speech data of the film *info*: from *cache_file*, or made now and saved there.

    Cached data that is not usable for this film is made again. The video is only read. Raises
    `SpeechUnusable` when the film cannot be checked, `SpeechFailed` when reading or detecting
    failed, `OSError` when the cache folder cannot be written or lacks room for the WAV, and
    `ToolNotFound` when ffmpeg is missing. Nothing is saved when it raises.
    """
    if info.duration_s > MAX_FILM_S:
        raise SpeechUnusable(
            f"the video claims a duration over the {MAX_FILM_S // 3600}-hour limit"
        )
    cached = load_speech(cache_file)
    if cached is not None and not _shortfall(info, cached):
        return cached
    if not info.audio:
        raise SpeechUnusable("the video has no audio stream")
    source = audio_source(info.audio[0].channel_layout)
    folder = cache_file.parent
    folder.mkdir(parents=True, exist_ok=True)
    needed = math.ceil(info.duration_s * BYTES_PER_S) + SPACE_MARGIN_BYTES
    _require_room(folder, needed)
    with work_folder(folder) as work:
        speech, complained = _listen(tools, info, source, work, needed, settings, reporter)
        if source is AudioSource.CENTRE and _speech_share(speech) < MIN_SPEECH_SHARE:
            _log.info("hardly any speech on the centre channel; reading all channels mixed")
            source = AudioSource.DOWNMIX
            speech, again = _listen(tools, info, source, work, needed, settings, reporter)
            complained = complained or again
    data = SpeechData(speech, source)
    problem = _shortfall(info, data)
    if problem:
        if not complained:
            raise SpeechUnusable(problem)
        # A drive that filled up can leave a short WAV behind a successful exit.
        _require_room(folder, needed)
        raise SpeechFailed(f"{problem}, and ffmpeg reported errors")
    save_speech(cache_file, data)
    return data
