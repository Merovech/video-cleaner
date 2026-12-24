"""mkvmerge command construction (pure): swap in a new video track, or append multi-part files."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from video_cleaner.cmdline import Option, flatten
from video_cleaner.tools import Tools

MAX_TITLE_CHARS = 200
_LANGUAGE = re.compile(r"[a-z]{3}")
# Controls (Cc), line and paragraph separators (Zl, Zp) and invisible format characters such as
# U+200B or the right-to-left override U+202E (Cf): none belongs in a track name.
_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Zl", "Zp", "Cf"})


@dataclass(frozen=True)
class SubtitleInput:
    """One subtitle file to add as a new track: its path, track name and ISO 639-2 language.

    The title and language reach mkvmerge as command-line arguments (never a shell string), but
    they are still checked here: a title is 1 to 200 characters with at least one visible one and
    no control, line-separator or invisible format characters (the resolver writes constants, so
    anything else is a damaged record), a language is three lowercase letters.
    """

    path: Path
    title: str
    language: str = "eng"

    def __post_init__(self) -> None:
        if not _LANGUAGE.fullmatch(self.language):
            raise ValueError(
                f"subtitle language must be three lowercase letters: {self.language!r}"
            )
        if not 1 <= len(self.title) <= MAX_TITLE_CHARS:
            raise ValueError(f"subtitle title must be 1 to {MAX_TITLE_CHARS} characters")
        if any(unicodedata.category(ch) in _FORBIDDEN_CATEGORIES for ch in self.title):
            raise ValueError(
                "subtitle title must not contain control, format or line-separator characters"
            )
        if not self.title.strip():
            raise ValueError("subtitle title must contain a visible character")


@dataclass(frozen=True)
class NewVideo:
    """The encoded video track: one file, or the pieces of one in order, all in one folder.

    *timestamps* is an mkvmerge timestamp file (``timestamp format v2``) with the time of every
    frame; without it the frames keep the times they have in the files, moved by *delay_ms*.
    """

    files: tuple[Path, ...]
    timestamps: Path | None = None
    delay_ms: int = 0

    def __post_init__(self) -> None:
        if not self.files:
            raise ValueError("a new video needs at least one file")
        if len({p.parent for p in (*self.files, *filter(None, (self.timestamps,)))}) > 1:
            raise ValueError("the files of a new video must be in one folder")

    @property
    def folder(self) -> Path | None:
        """Where mkvmerge has to be started: a film has more pieces than fit on a Windows
        command line with their full paths, so with *timestamps* they are given by name."""
        return self.files[0].parent if self.timestamps is not None else None

    def options(self) -> tuple[Option, ...]:
        """The options that apply to the first file, then the files."""
        named = [str(p) if self.folder is None else p.name for p in self.files]
        first, *rest = named
        options: list[Option] = []
        if self.timestamps is not None:
            options.append(("--timestamps", f"0:{self.timestamps.name}"))
        if self.delay_ms:
            options.append(("--sync", f"0:{self.delay_ms}"))
        return (*options, (first,), *((f"+{name}",) for name in rest))


def _subtitle_args(subtitle: SubtitleInput) -> tuple[str, ...]:
    """The options for the subtitle file, then the file: every other track stays untouched.

    mkvmerge options apply to the file that follows them. The new track is neither default nor
    forced, so a player keeps choosing its audio and subtitles as it did before. ``0:<title>``
    is one argument whatever the title holds, a leading ``-`` included.
    """
    return (
        "--language",
        f"0:{subtitle.language}",
        "--track-name",
        f"0:{subtitle.title}",
        "--default-track-flag",
        "0:0",
        "--forced-display-flag",
        "0:0",
        str(subtitle.path),
    )


def build_mux_cmd(
    tools: Tools,
    output: Path,
    sources: Sequence[Path],
    new_video: NewVideo | None,
    subtitle: SubtitleInput | None = None,
) -> list[str]:
    """mkvmerge argument list (no shell). ``--gui-mode`` makes progress print ``#GUI#progress N%``.

    With *new_video*: it is preceded by ``--no-chapters --no-global-tags --no-track-tags
    --no-attachments`` (mkvmerge options apply to the file that follows them), so it contributes
    only its video track, without the encoder's statistics tags; the single source follows
    with ``--no-video``, so every audio and subtitle track, the chapters, the global tags and
    all attachments (cover art included) come from the
    source by mkvmerge's defaults, with exactly one chapter edition. Several sources together
    with *new_video* are refused rather than guessed at. The command has to be run in
    ``new_video.folder`` when that is not None.

    Precondition: when *new_video* is given the source must have exactly one real video
    stream, because ``--no-video`` drops every video track of the source; enforced by
    ``decide()``.

    Without *new_video*: the sources are appended in order; mkvmerge's append syntax prefixes
    the second and later files with ``+``. The first source keeps its chapters and
    attachments.

    With *subtitle*, its options and file come after the source options, so it is added as one
    new last track (language, name, no default or forced flag) and nothing else changes.
    """
    if not sources:
        raise ValueError("at least one source file is required")
    cmd = [str(tools.mkvmerge), "--gui-mode", "-o", str(output)]
    extra = () if subtitle is None else _subtitle_args(subtitle)
    if new_video is not None:
        if len(sources) > 1:
            raise ValueError("new_video can be combined with exactly one source file")
        return [
            *cmd,
            *flatten(
                # The next file contributes only its video track:
                ("--no-chapters",),  # not its chapters
                ("--no-global-tags",),  # nor its global tags
                ("--no-track-tags",),  # nor the encoder's statistics tags
                ("--no-attachments",),  # nor attachments
                *new_video.options(),  # the new video track
                # The original contributes everything but its video:
                ("--no-video",),
                (str(sources[0]),),
                extra,
            ),
        ]
    first, *rest = sources
    return [*cmd, str(first), *(f"+{part}" for part in rest), *extra]
