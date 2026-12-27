"""`setup.ps1`, run in a copy of the repository folder with fake `uv` and `winget` commands."""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
POWERSHELL = shutil.which("powershell") if sys.platform == "win32" else None

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")

# Both write their arguments to calls.txt. `uv ... import` leaves a config, as the real one does;
# `winget install` of uv puts a uv where the PATH finds it.
UV = r"""@echo off
echo uv %*>>"%CALLS%"
echo %* | findstr /c:"video-cleaner import" >nul
if errorlevel 1 exit /b 0
if "%IMPORT_FAILS%"=="1" exit /b 2
mkdir "%LOCALAPPDATA%\video-cleaner" 2>nul
echo # imported>"%LOCALAPPDATA%\video-cleaner\config.toml"
exit /b 0
"""
WINGET = r"""@echo off
echo winget %*>>"%CALLS%"
if "%1"=="list" exit /b 1
echo %* | findstr /c:"astral-sh.uv" >nul && copy "%FAKES%\uv.hidden" "%FAKES%\uv.cmd" >nul
exit /b 0
"""


@dataclass
class Setup:
    repo: Path
    fakes: Path
    home: Path
    env: dict[str, str] = field(default_factory=dict)

    def run(self, *args: str, answers: Sequence[str] | None = None) -> tuple[int, str]:
        assert POWERSHELL is not None
        system = os.environ["SYSTEMROOT"]
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("VC_")},
            "PATH": os.pathsep.join([str(self.fakes), rf"{system}\System32", system]),
            "LOCALAPPDATA": str(self.home),
            "CALLS": str(self.repo / "calls.txt"),
            "FAKES": str(self.fakes),
            **self.env,
        }
        mode = [] if answers is not None else ["-NonInteractive"]
        done = subprocess.run(  # noqa: S603  # nosec B603
            [
                *(POWERSHELL, "-NoProfile", *mode, "-ExecutionPolicy", "Bypass"),
                *("-File", str(self.repo / "setup.ps1"), *args),
            ],
            env=env,
            cwd=self.repo,
            input="".join(f"{a}\n" for a in answers or ()),
            capture_output=True,
            text=True,
            timeout=90,
        )
        return done.returncode, " ".join((done.stdout + done.stderr).split())

    def calls(self) -> list[str]:
        path = self.repo / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def called(self, text: str) -> list[str]:
        return [line for line in self.calls() if text in line]

    @property
    def config(self) -> Path:
        return self.home / "video-cleaner" / "config.toml"


@pytest.fixture
def setup(tmp_path: Path) -> Setup:
    repo, fakes, home = tmp_path / "re po", tmp_path / "fakes", tmp_path / "home"
    for folder in (repo, fakes, home):
        folder.mkdir()
    for name in ("setup.ps1", "config.example.toml"):
        shutil.copy(ROOT / name, repo / name)
    (fakes / "uv.cmd").write_text(UV)
    (fakes / "winget.cmd").write_text(WINGET)
    return Setup(repo, fakes, home)


def test_a_new_setup_installs_everything_and_makes_a_config(setup: Setup) -> None:
    code, text = setup.run()
    assert code == 0, text
    assert setup.called("uv sync --frozen")
    assert setup.called("winget install --id Gyan.FFmpeg")
    assert setup.called("winget install --id MoritzBunkus.MKVToolNix")
    assert not setup.called("import")
    assert "library_root" in setup.config.read_text()
    assert "doctor" in setup.calls()[-1]


def test_uv_is_installed_when_it_is_missing(setup: Setup) -> None:
    (setup.fakes / "uv.cmd").rename(setup.fakes / "uv.hidden")
    code, text = setup.run()
    assert code == 0, text
    assert setup.called("winget install --id astral-sh.uv")
    assert setup.called("uv sync --frozen")


def test_without_tools_a_missing_uv_is_an_error(setup: Setup) -> None:
    (setup.fakes / "uv.cmd").unlink()
    code, text = setup.run("-SkipTools")
    assert code != 0
    assert "uv was not found" in text
    assert not setup.calls()


def test_work_from_another_machine_is_imported(setup: Setup, tmp_path: Path) -> None:
    move = tmp_path / "my move.zip"
    move.write_bytes(b"x")
    code, text = setup.run("-MoveFile", str(move), "-DataDir", r"C:\some films")
    assert code == 0, text
    [call] = setup.called("video-cleaner import")
    assert f'"{move}"' in call and r'--data-dir "C:\some films"' in call
    assert "--library" not in call
    assert "imported" in setup.config.read_text()  # not the example
    assert "video-cleaner start" in text


def test_another_path_to_the_library_is_passed_on(setup: Setup, tmp_path: Path) -> None:
    move = tmp_path / "move.zip"
    move.write_bytes(b"x")
    code, text = setup.run("-MoveFile", str(move), "-DataDir", r"C:\v", "-Library", r"\\nas\movies")
    assert code == 0, text
    [call] = setup.called("video-cleaner import")
    assert r"--library \\nas\movies" in call


def test_a_failed_import_ends_the_setup(setup: Setup, tmp_path: Path) -> None:
    move = tmp_path / "move.zip"
    move.write_bytes(b"x")
    setup.env["IMPORT_FAILS"] = "1"
    code, _ = setup.run("-MoveFile", str(move), "-DataDir", r"C:\v")
    assert code != 0
    assert not setup.config.exists()
    assert not setup.called("doctor")


def test_a_move_file_out_of_reach_is_reported_before_anything_is_installed(
    setup: Setup, tmp_path: Path
) -> None:
    code, text = setup.run("-MoveFile", str(tmp_path / "typo.zip"))
    assert code != 0
    assert "typo.zip cannot be read" in text and "NAS" in text
    assert not setup.calls()


def test_it_asks_for_the_move_file_and_the_folder(setup: Setup, tmp_path: Path) -> None:
    move = tmp_path / "move.zip"
    move.write_bytes(b"x")
    code, text = setup.run(answers=[str(move), ""])
    assert code == 0, text
    [call] = setup.called("video-cleaner import")
    assert str(move) in call
    assert r":\video-cleaner" in call  # the drive with the most free space


def test_a_second_run_leaves_the_config_alone(setup: Setup) -> None:
    setup.config.parent.mkdir(parents=True)
    setup.config.write_text("# mine\n")
    code, text = setup.run(answers=[])
    assert code == 0, text
    assert setup.config.read_text() == "# mine\n"
    assert not setup.called("import")


# --- the lid of a laptop -------------------------------------------------------------------

# Loads only the functions of setup.ps1; `powercfg` and the battery are replaced by fakes.
LID = r"""
$ast = [Management.Automation.Language.Parser]::ParseFile('SCRIPT', [ref]$null, [ref]$null)
$ast.EndBlock.Statements |
    Where-Object { $_ -is [Management.Automation.Language.FunctionDefinitionAst] } |
    ForEach-Object { . ([scriptblock]::Create($_.Extent.Text)) }
function Get-CimInstance { BATTERY }
function powercfg { 'POWERCFG' -split '\|' }
Show-LidWarning
"""
SETTING = "    Moegliche Einstellung: 003|    Netz: 0x0000000{}|    Akku: 0x00000001|"


@pytest.mark.parametrize(
    ("battery", "powercfg", "warns"),
    [
        ("'a battery'", SETTING.format(1), True),
        ("'a battery'", SETTING.format(0), False),  # nothing happens already
        ("", SETTING.format(1), False),  # a desktop has the setting too, but no lid
        ("'a battery'", "no such setting", False),
    ],
)
def test_a_lid_that_stops_the_encoding_is_mentioned(
    battery: str, powercfg: str, warns: bool
) -> None:
    assert POWERSHELL is not None
    script = LID.replace("SCRIPT", str(ROOT / "setup.ps1"))
    script = script.replace("BATTERY", battery).replace("POWERCFG", powercfg)
    done = subprocess.run(  # noqa: S603  # nosec B603
        [POWERSHELL, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0 and not done.stderr, done.stderr
    assert ("Closing the lid" in done.stdout) is warns
