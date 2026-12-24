"""Encoding in pieces: what is saved, what is carried on with, and that nothing is lost or moved."""

from __future__ import annotations

import dataclasses
import json
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from media import RecordingReporter, make_clip, run_command
from video_cleaner import pieces, stopping
from video_cleaner.config import Settings
from video_cleaner.frametimes import read_frame_times
from video_cleaner.pieces import Checkpoint, Frames, Key, NoMatch, Run
from video_cleaner.probe import MediaInfo, probe
from video_cleaner.runner import mux
from video_cleaner.tools import Tools, locate_tools
from video_cleaner.verify import decode_errors

KEY = Key(((1000, 1.25),), "slow", 95.0, 16, 24, "ffmpeg version 9.0.2")
SAVED = Checkpoint(KEY, crf=21, projected_saving=0.4, duration_s=600.0)


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_bytes(b"x")


# --- the checkpoint ------------------------------------------------------------------------


def test_a_checkpoint_comes_back_as_it_was_saved(tmp_path: Path) -> None:
    saved = dataclasses.replace(
        SAVED,
        runs=(Run(0, 0, 0.0, 3), Run(2, 8640, 360.021, None)),
        encoded=True,
        own_times=True,
        no_resume="why",
        given_up="because",
    )
    pieces.save(tmp_path / "pieces", saved)
    assert pieces.load(tmp_path / "pieces", KEY) == (saved, "")


@pytest.mark.parametrize(
    ("change", "named"),
    [
        ({"sources": ((1000, 1.5),)}, "sources"),
        ({"sources": ((1001, 1.25),)}, "sources"),
        ({"preset": "medium"}, "preset"),
        ({"vmaf_target": 94.0}, "vmaf_target"),
        ({"crf_min": 17}, "crf_min"),
        ({"crf_max": 23}, "crf_max"),
        ({"ffmpeg": "ffmpeg version 9.1"}, "ffmpeg"),
    ],
)
def test_a_checkpoint_made_from_or_with_something_else_is_not_used(
    tmp_path: Path, change: dict[str, Any], named: str
) -> None:
    pieces.save(tmp_path, SAVED)
    found, why = pieces.load(tmp_path, dataclasses.replace(KEY, **change))
    assert found is None
    assert named in why


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        "null",
        '{"version": 1}',
        "NOT_THE_VERSION",
        "RUNS_ARE_TEXT",
        "NEGATIVE_PIECES",
        "NOT_A_NUMBER",
        "\x00" * 400,
    ],
)
def test_a_damaged_checkpoint_is_not_used(tmp_path: Path, text: str) -> None:
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=(Run(0, 0, 0.0, 3),)))
    path = tmp_path / pieces.CHECKPOINT
    data = json.loads(path.read_text(encoding="utf-8"))
    if text == "NOT_THE_VERSION":
        data["version"] = 99
    elif text == "RUNS_ARE_TEXT":
        data["runs"] = "many"
    elif text == "NEGATIVE_PIECES":
        data["runs"][0]["pieces"] = -1
    elif text == "NOT_A_NUMBER":
        data["duration_s"] = float("nan")
    path.write_text(json.dumps(data) if text.isupper() else text, encoding="utf-8")
    found, why = pieces.load(tmp_path, KEY)
    assert found is None
    assert why
    assert pieces.saved_share(tmp_path) is None


def test_no_checkpoint_is_not_a_problem_worth_a_reason(tmp_path: Path) -> None:
    assert pieces.load(tmp_path / "nothing", KEY) == (None, "")
    assert pieces.saved_share(tmp_path / "nothing") is None


# --- how much is saved ---------------------------------------------------------------------


def test_the_piece_being_written_does_not_count(tmp_path: Path) -> None:
    _touch(tmp_path, "r0-00000.mkv", "r0-00001.mkv", "r0-00002.mkv")
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=(Run(0, 0, 0.0, None),)))
    assert pieces.saved_share(tmp_path) == pytest.approx(2 * pieces.PIECE_S / 600.0)


def test_a_later_run_counts_from_where_it_started(tmp_path: Path) -> None:
    _touch(tmp_path, "r0-00000.mkv", "r0-00001.mkv", "r3-00000.mkv", "r3-00001.mkv")
    runs = (Run(0, 0, 0.0, 2), Run(3, 5760, 240.0, None))
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=runs))
    assert pieces.saved_share(tmp_path) == pytest.approx((240.0 + pieces.PIECE_S) / 600.0)


def test_nothing_finished_is_a_share_of_zero(tmp_path: Path) -> None:
    pieces.save(tmp_path, SAVED)
    assert pieces.saved_share(tmp_path) == 0.0
    _touch(tmp_path, "r0-00000.mkv")
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=(Run(0, 0, 0.0, None),)))
    assert pieces.saved_share(tmp_path) == 0.0


def test_a_finished_encode_is_saved_whole_and_never_more(tmp_path: Path) -> None:
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=(Run(0, 0, 0.0, 6),), encoded=True))
    assert pieces.saved_share(tmp_path) == 1.0
    _touch(tmp_path, *(f"r0-{i:05d}.mkv" for i in range(9)))
    pieces.save(tmp_path, dataclasses.replace(SAVED, runs=(Run(0, 0, 0.0, None),)))
    assert pieces.saved_share(tmp_path) == 1.0


# --- where to carry on ---------------------------------------------------------------------


def test_the_seek_is_halfway_between_two_frames_counted_from_the_files_start() -> None:
    frames = Frames((0.5, 0.6, 0.7, 0.8), start_s=0.5)
    assert frames.seek_s(0) == 0.0
    assert frames.seek_s(2) == pytest.approx(0.15)


# --- the real thing ------------------------------------------------------------------------

CLIP_S = 12.0
ARGS = ["-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "48", "-crf", "16"]


@pytest.fixture(scope="module")
def tools() -> Tools:
    return locate_tools()


@pytest.fixture(autouse=True)
def _short_pieces(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("integration"):
        monkeypatch.setattr(pieces, "PIECE_S", 2)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        library_root=tmp_path / "library",
        scratch_dir=tmp_path / "scratch",
        completed_dir=tmp_path / "completed",
        state_db=tmp_path / "state.db",
        log_dir=tmp_path / "logs",
        preset="ultrafast",
    )


def _late(tools: Tools, tmp_path: Path, name: str, video_s: float, audio_s: float) -> Path:
    """A clip whose video and audio start *video_s* and *audio_s* into the film, with uneven
    frame times."""
    base = make_clip(tools, tmp_path / "base.mkv", duration_s=CLIP_S, rate="24000/1001")
    out = tmp_path / name
    ffmpeg = str(tools.ffmpeg)
    inputs = ["-itsoffset", str(video_s), "-i", str(base), "-itsoffset", str(audio_s), "-i"]
    uneven = ["-vf", "select='mod(n,17)'", "-fps_mode", "passthrough"]
    copy = ["-map", "0:v", "-map", "1:a", *uneven, *ARGS, "-c:a", "copy"]
    run_command([ffmpeg, "-nostdin", "-v", "error", "-y", *inputs, str(base), *copy, str(out)])
    return out


class _Film:
    """One film taken through `pieces` the way a run does it."""

    def __init__(self, tools: Tools, tmp_path: Path, source: Path) -> None:
        self.tools, self.settings, self.rep = tools, _settings(tmp_path), RecordingReporter()
        self.info = probe(source, tools, self.rep)
        self.placed = self.info
        if not pieces.is_matroska(self.info):
            whole = tmp_path / "whole.mkv"
            mux(tools, [source], None, whole, self.rep)
            self.placed = probe(whole, tools, self.rep)
        self.line = pieces.timeline(tools, self.info, self.placed, self.rep)
        self.folder = tmp_path / "pieces"
        self.output = tmp_path / "out.mkv"

    def saved(self) -> Checkpoint:
        found, _ = pieces.load(self.folder, KEY)
        return found or dataclasses.replace(SAVED, crf=26, duration_s=self.info.duration_s)

    def encode(self) -> pieces.Encoded:
        return pieces.encode_pieces(
            self.tools, self.info, self.line, self.saved(), self.folder, self.settings, self.rep
        )

    def stop_after(self, count: int, monkeypatch: pytest.MonkeyPatch) -> None:
        """Encode until *count* pieces of this run are finished, then stop, like a stop time.

        A clip this small can be done before the stop is seen: what a slower encode would not
        have written yet is taken away, so the next piece is always a half-written one.
        """
        run = max((r.number for r in self.saved().runs), default=-1) + 1
        begun = self.folder / f"r{run}-{count:05d}.mkv"

        def now() -> datetime:
            return datetime(2026, 1, 1) + timedelta(hours=begun.exists())

        with monkeypatch.context() as slow:
            slow.setattr("video_cleaner.tools._WAIT_SLICE_S", 0.002)
            with (
                stopping.stop_at(datetime(2026, 1, 1, 1), now),
                pytest.raises(stopping.StopRequested),
            ):
                self.encode()
        begun.write_bytes(begun.read_bytes()[: begun.stat().st_size // 2])
        for index in range(count + 1, 99):
            (self.folder / f"r{run}-{index:05d}.mkv").unlink(missing_ok=True)

    def join(self, encoded: pieces.Encoded) -> list[float]:
        mux(self.tools, [self.placed.path], encoded.video, self.output, self.rep)
        return read_frame_times(self.tools, self.output, self.rep, label="output")


def _audio_start(tools: Tools, path: Path) -> float:
    start = probe(path, tools, RecordingReporter()).audio[0].start_s
    assert start is not None
    return start


CLIPS = [
    pytest.param("plain.mkv", 0.0, 0.0, id="plain"),
    pytest.param("both.mkv", 0.5, 0.5, id="starts late"),
    pytest.param("video.mkv", 0.4, 0.0, id="video starts late"),
    pytest.param("audio.mkv", 0.0, 0.4, id="audio starts late"),
    pytest.param("plain.mp4", 0.0, 0.0, id="mp4"),
    pytest.param("video.mp4", 0.4, 0.0, id="mp4, video starts late"),
    pytest.param("audio.mp4", 0.0, 0.4, id="mp4, audio starts late"),
]


@pytest.mark.integration
@pytest.mark.parametrize(("name", "video_s", "audio_s"), CLIPS)
def test_a_film_stopped_twice_has_every_frame_at_its_own_time(
    tools: Tools,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    video_s: float,
    audio_s: float,
) -> None:
    film = _Film(tools, tmp_path, _late(tools, tmp_path, name, video_s, audio_s))
    film.stop_after(1, monkeypatch)
    film.stop_after(1, monkeypatch)
    encoded = film.encode()

    want = read_frame_times(tools, film.placed.path, film.rep, label="source")
    assert len(encoded.resumed_at_s) == 2
    counted = [when - film.placed.start_s for when in want]
    for at in encoded.resumed_at_s:  # halfway between two frames, so that no rounding matters
        gaps = sorted(abs(at - when) for when in counted)[:2]
        assert gaps[0] == pytest.approx(gaps[1], abs=0.0011) and gaps[0] > 0.01
    got = film.join(encoded)
    assert len(got) == len(want) == len(encoded.times)
    assert max(abs(a - b) for a, b in zip(got, want, strict=True)) < 0.0011
    assert _audio_start(tools, film.output) == pytest.approx(
        _audio_start(tools, film.placed.path), abs=0.0011
    )
    assert decode_errors(tools, film.output, film.rep) == ""


@pytest.mark.integration
def test_a_film_that_is_never_stopped_is_one_run(tools: Tools, tmp_path: Path) -> None:
    film = _Film(tools, tmp_path, _late(tools, tmp_path, "film.mkv", 0.4, 0.0))
    encoded = film.encode()
    assert encoded.resumed_at_s == ()
    assert len(encoded.video.files) == 6
    assert film.join(encoded) == pytest.approx(film.line.placed, abs=0.0011)


@pytest.mark.integration
def test_a_finished_encode_is_not_repeated(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    first = film.encode()
    monkeypatch.setattr(pieces, "build_pieces_cmd", None)
    assert film.encode() == first


@pytest.mark.integration
@pytest.mark.parametrize(
    ("damage", "kept"),
    # With a piece missing, the one before it looks like the one that was being written.
    [("cut", ["r0-00000.mkv"]), ("zeros", ["r0-00000.mkv"]), ("gone", [])],
)
def test_a_damaged_piece_and_all_after_it_are_encoded_again(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str, kept: list[str]
) -> None:
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    film.stop_after(3, monkeypatch)
    bad = film.folder / "r0-00001.mkv"
    data = bad.read_bytes()
    if damage == "gone":
        bad.unlink()
    else:
        half = len(data) // 2
        bad.write_bytes(data[:half] + (b"" if damage == "cut" else bytes(len(data) - half)))
    encoded = film.encode()
    names = [p.name for p in encoded.video.files]
    assert names[: len(kept) + 1] == [*kept, "r1-00000.mkv"]
    assert film.join(encoded) == pytest.approx(film.line.placed, abs=0.0011)
    assert decode_errors(tools, film.output, film.rep) == ""


@pytest.mark.integration
def test_a_last_piece_that_does_not_decode_is_encoded_again(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frames are all there, only what is in one of them is damaged."""
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    film.stop_after(2, monkeypatch)

    def damaged(tools: Tools, path: Path, reporter: Any) -> str:
        return "broken" if path.name == "r0-00001.mkv" else decode_errors(tools, path, reporter)

    monkeypatch.setattr("video_cleaner.pieces.decode_errors", damaged)
    encoded = film.encode()
    assert [p.name for p in encoded.video.files][:2] == ["r0-00000.mkv", "r1-00000.mkv"]


@pytest.mark.integration
def test_pieces_that_are_not_this_films_frames_are_not_carried_on_with(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    film.stop_after(2, monkeypatch)
    shutil.copyfile(film.folder / "r0-00000.mkv", film.folder / "r0-00001.mkv")
    with pytest.raises(NoMatch, match=r"r0-00001\.mkv"):
        film.encode()


def _missing_a_frame(line: pieces.Timeline) -> pieces.Timeline:
    """As if the source stored a frame (the 200th) that the decoder does not give out."""
    assert line.frames is not None
    times = line.frames.times
    extra = (*times[:200], (times[199] + times[200]) / 2, *times[200:])
    frames = dataclasses.replace(line.frames, times=extra)
    return dataclasses.replace(line, frames=frames, placed=extra)


@pytest.mark.integration
def test_frames_that_do_not_match_keep_their_own_times_when_never_stopped(
    tools: Tools, tmp_path: Path
) -> None:
    film = _Film(tools, tmp_path, _late(tools, tmp_path, "film.mkv", 0.4, 0.0))
    right = film.line.placed
    film.line = _missing_a_frame(film.line)
    encoded = film.encode()
    assert encoded.times == pytest.approx(right, abs=0.0011)
    assert film.join(encoded) == pytest.approx(right, abs=0.0011)
    assert film.encode() == encoded  # and again after a stop in a later step


@pytest.mark.integration
def test_frames_that_do_not_match_cannot_be_carried_on_with(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    film.stop_after(1, monkeypatch)
    film.line = _missing_a_frame(film.line)
    with pytest.raises(NoMatch):
        film.encode()


@pytest.mark.integration
def test_the_progress_of_a_resumed_encode_is_that_of_the_whole_film(
    tools: Tools, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    film = _Film(tools, tmp_path, make_clip(tools, tmp_path / "film.mkv", duration_s=CLIP_S))
    film.stop_after(4, monkeypatch)
    film.rep.stages.clear()
    film.rep.updates.clear()
    film.encode()
    assert any("from 66%" in stage for stage in film.rep.stages)
    encoding = [u.percent for u in film.rep.updates if u.fps is not None and u.percent is not None]
    assert encoding and min(encoding) >= 60.0


# --- which films -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("container", "can"),
    [
        ("matroska,webm", True),
        ("mov,mp4,m4a,3gp,3g2,mj2", True),
        ("avi", False),
        ("mpegts", False),
        ("", False),
    ],
)
def test_only_mkv_and_mp4_are_encoded_in_pieces(container: str, can: bool, tmp_path: Path) -> None:
    info = MediaInfo(tmp_path / "f", 1, 1.0, 60.0, container, None, (), (), 0, 0)
    assert pieces.can_resume(info) is can


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("0.000,K__\nN/A,___\n0.080,___\n", "without a time"),
        ("0.000,K__\n0.040,___\n0.040,___\n", "same time"),
        ("", "no video frames"),
    ],
)
def test_a_source_without_a_time_for_every_frame_is_encoded_in_one_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str, why: str
) -> None:
    _ffprobe_says(monkeypatch, text)
    info = MediaInfo(tmp_path / "f.mkv", 1, 1.0, 60.0, "matroska,webm", None, (), (), 0, 0)
    info = dataclasses.replace(info, start_s=0.083)
    line = pieces.timeline(_no_tools(), info, info, RecordingReporter())
    assert line.frames is None
    assert why in line.reason
    assert line.delay_s == pytest.approx(0.083)  # ffmpeg takes the start of the file off


def test_frames_a_player_does_not_show_do_not_count(monkeypatch: pytest.MonkeyPatch) -> None:
    _ffprobe_says(monkeypatch, "-0.040,KD_\n0.080,___\n0.000,K__\n0.040,___\n")
    times = read_frame_times(_no_tools(), Path("f.mkv"), RecordingReporter(), label="x")
    assert times == [0.0, 0.04, 0.08]


def _no_tools() -> Tools:
    return Tools(ffmpeg=Path("ffmpeg"), ffprobe=Path("ffprobe"), mkvmerge=Path("mkvmerge"))


def _ffprobe_says(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    from video_cleaner.tools import ToolResult

    def fake(cmd: Any, *, parser: Any, **kwargs: Any) -> ToolResult:
        list(parser(text.splitlines(keepends=True)))
        return ToolResult(returncode=0, stdout="", stderr_tail="")

    monkeypatch.setattr("video_cleaner.frametimes.run_tool", fake)
