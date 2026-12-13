from __future__ import annotations

import os
import socket
import subprocess
import sys
import wave
from collections.abc import Callable, Sequence
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import numpy as np
import numpy.typing as npt
import pytest

from video_cleaner.subtitles.vad_worker import (
    Model,
    detect,
    load_model,
    main,
    speech_from_probabilities,
)


def write_wav(path: Path, *, samples: int = 1024, rate: int = 16_000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(2 * channels * samples))


def speaking_model() -> Model:
    """A load function for a model that gives every window a probability of 0.9."""

    def model(audio: npt.NDArray[np.float32]) -> object:
        return np.full((len(audio) // 512, 1), 0.9, dtype=np.float32)

    return model


def broken_load() -> Model:
    raise RuntimeError("no model\nsecond line of the message")


def test_probabilities_become_hundred_hertz_speech() -> None:
    probs = np.array([0.9, 0.1], dtype=np.float32)
    assert speech_from_probabilities(probs).tolist() == [True] * 3 + [False] * 3


def test_exactly_the_threshold_is_not_speech() -> None:
    assert not speech_from_probabilities(np.array([0.5], dtype=np.float32)).any()


def test_the_model_gets_a_writable_scaled_copy_padded_to_whole_windows() -> None:
    seen: dict[str, object] = {}

    def model(audio: npt.NDArray[np.float32]) -> object:
        seen.update(
            length=len(audio),
            writable=audio.flags.writeable,
            dtype=audio.dtype,
            first=float(audio[0]),
        )
        audio[-64:] = 0  # the real model writes into its input
        return np.zeros((len(audio) // 512, 1), dtype=np.float32)

    samples = np.full(1000, 16384, dtype=np.int16)
    detect(samples, model)
    assert seen == {"length": 1024, "writable": True, "dtype": np.float32, "first": 0.5}
    assert samples[-1] == 16384


def test_the_model_hears_the_whole_track_in_one_call() -> None:
    # It carries state from one internal batch to the next, so the track is never cut up. An
    # aligned track gets a whole window of padding, as in the run the thresholds come from.
    lengths: list[int] = []

    def model(audio: npt.NDArray[np.float32]) -> object:
        lengths.append(len(audio))
        return np.zeros((len(audio) // 512, 1), dtype=np.float32)

    speech = detect(np.zeros(512 * 20_000, dtype=np.int16), model)
    assert lengths == [512 * 20_001]
    assert len(speech) == 512 * 20_001 // 160


def test_main_writes_the_speech_array(tmp_path: Path) -> None:
    wav, out = tmp_path / "in.wav", tmp_path / "out.npy"
    write_wav(wav)
    assert main([str(wav), str(out)], load=speaking_model) == 0
    speech = np.load(out, allow_pickle=False)
    assert speech.dtype == np.bool_
    assert speech.tolist() == [True] * (1536 // 160)


def test_main_gives_the_model_the_samples_of_the_wav_at_full_scale_one(tmp_path: Path) -> None:
    # Signed 16-bit, low byte first: 16384 is half of full scale, either way.
    wav, out = tmp_path / "in.wav", tmp_path / "out.npy"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes(np.array([16384, -16384], dtype=np.int16).tobytes())
    heard: list[float] = []

    def model(audio: npt.NDArray[np.float32]) -> object:
        heard.extend(audio[:3].tolist())
        return np.zeros((len(audio) // 512, 1), dtype=np.float32)

    assert main([str(wav), str(out)], load=lambda: model) == 0
    assert heard == [0.5, -0.5, 0.0]


@pytest.mark.parametrize("problem", ["stereo", "8 kHz", "not a wav", "model fails to load"])
def test_main_fails_with_one_line_and_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], problem: str
) -> None:
    wav, out = tmp_path / "in.wav", tmp_path / "out.npy"
    load: Callable[[], Model] = speaking_model
    if problem == "stereo":
        write_wav(wav, channels=2)
    elif problem == "8 kHz":
        write_wav(wav, rate=8_000)
    elif problem == "not a wav":
        wav.write_bytes(b"this is not audio")
    else:
        write_wav(wav)
        load = broken_load
    assert main([str(wav), str(out)], load=load) == 1
    assert not out.exists()
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_main_rejects_a_wrong_command_line(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["only-one"], load=speaking_model) == 1
    assert "usage" in capsys.readouterr().err


def test_check_only_loads_the_model() -> None:
    assert main(["--check"], load=lambda: lambda audio: None) == 0


def test_check_reports_a_model_that_does_not_load(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--check"], load=broken_load) == 1
    assert capsys.readouterr().err == "RuntimeError: no model second line of the message\n"


class FakeOnnxRuntime(MetaPathFinder, Loader):
    """Stands in for `import onnxruntime` and notes what was set when it started."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        return ModuleSpec(fullname, self) if fullname == "onnxruntime" else None

    def exec_module(self, module: ModuleType) -> None:
        self.events.append(f"start, disabled={os.environ.get('ORT_DISABLE_TELEMETRY')}")
        vars(module)["disable_telemetry_events"] = lambda: self.events.append("events off")


def test_load_model_turns_telemetry_off_before_the_model_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # onnxruntime reports to Microsoft unless told not to, from native code that no socket patch
    # sees: the variable has to be there before it starts.
    events: list[str] = []
    vad = ModuleType("faster_whisper.vad")
    vars(vad)["get_vad_model"] = lambda: events.append("model")
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    # Set and then removed, so that teardown also takes the fake out of `sys.modules` again.
    monkeypatch.setitem(sys.modules, "onnxruntime", ModuleType("onnxruntime"))
    monkeypatch.delitem(sys.modules, "onnxruntime")
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    monkeypatch.setattr(sys, "meta_path", [FakeOnnxRuntime(events), *sys.meta_path])
    load_model()
    assert events == ["start, disabled=1", "events off", "model"]


@pytest.mark.integration
def test_the_real_model_hears_no_speech_in_silence_and_opens_no_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError("the detector used the network")

    # The class itself stays: `ssl`, imported while the model loads, subclasses it.
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    speech = detect(np.zeros(48_000, dtype=np.int16), load_model())
    assert len(speech) == 94 * 512 // 160
    assert not speech.any()


@pytest.mark.integration
def test_the_worker_runs_as_a_child_process(tmp_path: Path) -> None:
    wav, out = tmp_path / "in.wav", tmp_path / "out.npy"
    write_wav(wav, samples=16_000)
    command = [sys.executable, "-P", "-m", "video_cleaner.subtitles.vad_worker"]
    for arguments in (["--check"], [str(wav), str(out)]):
        done = subprocess.run(  # noqa: S603
            [*command, *arguments], capture_output=True, text=True, timeout=120, check=False
        )
        # onnxruntime logs warnings of its own to stderr (on a CI runner: "device_discovery ...
        # Skipping pci_bus_id"); they are not ours and say nothing is wrong. An error of ours
        # would be a traceback or a line of the `Type: message` form `main` prints.
        ours = [line for line in done.stderr.splitlines() if "onnxruntime" not in line]
        assert (done.returncode, ours) == (0, [])
    assert not np.load(out, allow_pickle=False).any()
