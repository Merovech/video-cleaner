"""The speech detector, run as a child process.

    python -P -m video_cleaner.subtitles.vad_worker WAV OUT.npy
    python -P -m video_cleaner.subtitles.vad_worker --check

Silero VAD (the ONNX model shipped inside faster-whisper) listens to a 16 kHz mono 16-bit WAV,
and a bool array at 100 values a second is saved to OUT.npy: True where there is speech.
`--check` only loads the model. A failure is one line on stderr and exit code 1.

It is a process of its own so that a crash or a hang cannot take the job with it, it can be
given a timeout, and its memory is returned.
"""

from __future__ import annotations

import os
import sys
import wave
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

SAMPLE_RATE = 16_000
#: The samples one probability of the model covers.
WINDOW = 512
#: A window is speech when its probability is above this.
THRESHOLD = 0.5
#: The samples of one value of the result: 100 a second.
_FRAME = SAMPLE_RATE // 100
_SAMPLE_BYTES = 2
_USAGE = "usage: vad_worker WAV OUT.npy | --check"

#: Takes the whole track (float32, a whole number of windows) and may write into it; returns
#: one probability per window.
Model = Callable[[npt.NDArray[np.float32]], object]


def speech_from_probabilities(probs: npt.NDArray[np.float32]) -> npt.NDArray[np.bool_]:
    """The model's per-window probabilities as speech at 100 values a second.

    Each value takes the window that its middle sample falls in.
    """
    frames = len(probs) * WINDOW // _FRAME
    windows = np.minimum((np.arange(frames) * _FRAME + _FRAME // 2) // WINDOW, len(probs) - 1)
    return np.asarray(probs[windows] > THRESHOLD, dtype=np.bool_)


def detect(samples: npt.NDArray[np.int16], model: Model) -> npt.NDArray[np.bool_]:
    """Where there is speech in *samples* (16 kHz mono).

    The model is called once for the whole track: it carries state across its internal batches,
    so cutting the track up would change the result. *samples* is not modified.
    """
    audio = samples.astype(np.float32) / 32768.0
    # An aligned track gets a whole window more: the thresholds were measured this way.
    audio = np.pad(audio, (0, WINDOW - len(audio) % WINDOW))
    probs = np.asarray(model(audio), dtype=np.float32).reshape(-1)
    return speech_from_probabilities(probs)


def load_model() -> Model:
    """The Silero model from faster-whisper's own files; nothing is downloaded.

    onnxruntime, which runs the model, reports usage to Microsoft by default. The variable
    stops its own uploader and must be set before the library starts. The Windows build has no
    uploader and hands events to the operating system instead; the call turns off all but the
    essential ones, and one may be written before it.
    """
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime  # type: ignore[import-untyped]
    from faster_whisper.vad import get_vad_model  # type: ignore[import-untyped]

    onnxruntime.disable_telemetry_events()
    model: Model = get_vad_model()
    return model


def _read_wav(path: str) -> npt.NDArray[np.int16]:
    with wave.open(path, "rb") as wav:
        found = (wav.getnchannels(), wav.getframerate(), wav.getsampwidth())
        if found != (1, SAMPLE_RATE, _SAMPLE_BYTES):
            raise ValueError(
                f"need 1 channel, {SAMPLE_RATE} Hz, {_SAMPLE_BYTES} bytes a sample; "
                f"got {found[0]}, {found[1]} Hz, {found[2]}"
            )
        data = wav.readframes(wav.getnframes())
    return np.frombuffer(data, dtype="<i2")


def main(argv: Sequence[str] | None = None, *, load: Callable[[], Model] = load_model) -> int:
    """Run the command line (see the module docstring); returns the exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if args == ["--check"]:
            load()
            return 0
        if len(args) != 2:
            raise ValueError(_USAGE)
        wav_path, out_path = args
        speech = detect(_read_wav(wav_path), load())
        # Through a file object: given a name, `np.save` would append ".npy" to one without it.
        with open(out_path, "wb") as out:
            np.save(out, speech, allow_pickle=False)
    except Exception as error:
        message = " ".join(str(error).split())
        print(f"{type(error).__name__}: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
