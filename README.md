# video-cleaner

A Python command-line tool that re-encodes a video library to HEVC (x265) to reclaim disk space,
without ever modifying the source library.

`video-cleaner start --until 07:00` does everything in one go (survey, subtitle lookups, plan,
encode), stops on time, in the middle of a film if need be, and carries on from there the next night.

Status: early development. `start`, `doctor`, `survey`, `plan`, `calibrate`, `run`,
`status` and `report` work: `run` encodes with x265 at a per-file CRF found by a VMAF sample
search and keeps an output only if it passes the VMAF guard and is at least 10% smaller.

Subtitles: `survey` checks which files lack an English subtitle, `subs resolve | status |
retry` finds one for each (a sidecar file, your own subtitle folders, then OpenSubtitles; each is
aligned with ffsubsync to where the film's audio has speech and its timing checked against it;
`auth` stores the OpenSubtitles credentials) and `run` adds it to the
MKV as a new track. OpenSubtitles allows a limited number of downloads a day, so the lookups
spread over days. See the [daily routine](docs/usage.md#daily-routine) for `start` and the
single steps, and [docs/usage.md](docs/usage.md) for all commands, the run model, all settings and
where logs go.

## Setup (Windows)

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Creates the Python 3.12 environment with `uv`, installs ffmpeg and MKVToolNix through winget,
creates a private `%LOCALAPPDATA%\video-cleaner\config.toml` from `config.example.toml` and runs
`video-cleaner doctor`. Safe to rerun. It can also carry on with the work of another machine: see
[Moving to another machine](docs/usage.md#moving-to-another-machine). Several machines can also work
on one library at the same time: see
[Several machines on one library](docs/usage.md#several-machines-on-one-library).

## Principles

- The library root is read-only: the tool never writes to, renames or deletes anything there.
- A re-encode is accepted only if the result is at least 10% smaller; otherwise the original stays.
- Audio, chapters, attachments and all audio/subtitle tracks are copied untouched. A subtitle
  that is found is added as one new English track (not default, not forced).
- 4K, already-HEVC/AV1, low-bitrate and small files are left alone (not re-encoded).
- Encode candidates that are HDR, Dolby Vision, interlaced or have several video streams are
  flagged and skipped for review (when a subtitle is found for one, it is remuxed with its video
  untouched).

## Requirements

- Python 3.11 or 3.12
- [uv](https://docs.astral.sh/uv/)
- ffmpeg and ffprobe built with `libx265` and `libvmaf`
- MKVToolNix (`mkvmerge`)
- For subtitles: `ffsubsync` and the Silero speech detector in `faster-whisper` (both installed
  with the environment) and, for OpenSubtitles, an account with an API key (`video-cleaner auth`)

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run video-cleaner --help
```

Copy `config.example.toml` to `%LOCALAPPDATA%\video-cleaner\config.toml` and edit it. Individual values
can be overridden with `VC_*` environment variables.

## Licence

MIT. See [LICENSE](LICENSE). The licences of the Python packages it uses, including the
copyleft ones, are listed in [docs/usage.md](docs/usage.md#third-party-licences).
