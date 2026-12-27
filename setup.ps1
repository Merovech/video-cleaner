<#
.SYNOPSIS
    Set up video-cleaner on Windows: Python 3.12 venv, dependencies, ffmpeg, MKVToolNix,
    a private config file or the work of another machine, then a self-check.

.DESCRIPTION
    Idempotent: every step checks first and is skipped when already done, so the script can be
    rerun safely. Nothing is downloaded or executed from an arbitrary URL: Python packages come
    from the locked uv.lock (uv sync --frozen) and external tools only through winget.

    Requires winget (App Installer), which also installs uv (https://docs.astral.sh/uv/) when it
    is missing.
    Run from the repository root:  powershell -ExecutionPolicy Bypass -File .\setup.ps1

    To carry on with the work of another machine, run `uv run video-cleaner export FILE` there and
    give FILE here: when the script asks for it, or with -MoveFile.
#>
[CmdletBinding()]
param(
    # A file made by `video-cleaner export` on another machine.
    [string]$MoveFile,
    # With a move file: the folder for films in progress and finished ones.
    # Default: \video-cleaner on the drive with the most free space.
    [string]$DataDir,
    # With a move file: the path of the library on this machine, if it is not the one it had there.
    [string]$Library,
    # Skip the winget installs (for example when ffmpeg and MKVToolNix are managed elsewhere).
    [switch]$SkipTools
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
$PythonVersion = '3.12'

function Write-Step([string]$Message) {
    Write-Host "==> $Message"
}

function Assert-Command([string]$Name, [string]$Hint) {
    if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
        throw "$Name was not found on PATH. $Hint"
    }
}

function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE"
    }
}

function Install-WingetPackage([string]$Id) {
    # winget list returns non-zero when the package is not installed. Windows PowerShell 5.1
    # turns redirected native stderr into errors, so relax 'Stop' for this probe only.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & winget list --id $Id -e --accept-source-agreements *> $null
        $installed = ($LASTEXITCODE -eq 0)
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($installed) {
        Write-Step "$Id already installed"
        return
    }
    Write-Step "Installing $Id with winget"
    Invoke-Native 'winget' @('install', '--id', $Id, '-e', '--accept-package-agreements', '--accept-source-agreements')
}

function Update-SessionPath {
    # An install changes PATH for new shells only: add what is new to this one.
    $known = $env:PATH -split ';'
    foreach ($scope in 'Machine', 'User') {
        $folders = [Environment]::GetEnvironmentVariable('PATH', $scope) -split ';'
        foreach ($folder in $folders | Where-Object { $_ -and $known -notcontains $_ }) {
            $env:PATH += ";$folder"
        }
    }
}

function Read-Answer([string]$Question) {
    # '' when nobody can answer (-NonInteractive, or the input has ended).
    if ([Environment]::GetCommandLineArgs() -match '^-noni') { return '' }
    return "$(Read-Host $Question)".Trim().Trim('"')
}

function Get-DefaultDataDir {
    $drives = [IO.DriveInfo]::GetDrives() | Where-Object { $_.DriveType -eq 'Fixed' -and $_.IsReady }
    $drive = $drives | Sort-Object AvailableFreeSpace -Descending | Select-Object -First 1
    return Join-Path $drive.Name 'video-cleaner'
}

function Show-LidWarning {
    # What closing the lid does on mains power (0: nothing). Nothing is changed here. /qh: most
    # laptops hide the setting. A desktop has it too, but no battery (and no lid).
    if (-not (Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue)) { return }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $lines = & powercfg /qh SCHEME_CURRENT SUB_BUTTONS LIDACTION 2> $null
        $values = @($lines | Select-String ':\s*0x([0-9a-f]{8})\s*$')
    } finally {
        $ErrorActionPreference = $previous
    }
    if ($values.Count -lt 2) { return }
    # The last two numbers are the settings for mains power and for battery.
    $mains = [Convert]::ToInt32($values[-2].Matches[0].Groups[1].Value, 16)
    if ($mains -ne 0) {
        Write-Warning ('Closing the lid sends this laptop to sleep, which stops the encoding until ' +
            'it is opened. To change that for mains power: powercfg /setacvalueindex ' +
            'SCHEME_CURRENT SUB_BUTTONS LIDACTION 0; powercfg /setactive SCHEME_CURRENT')
    }
}

Push-Location $RepoRoot
try {
    if (-not $env:LOCALAPPDATA) {
        throw 'LOCALAPPDATA is not set; cannot place the config file.'
    }
    $ConfigDir = Join-Path $env:LOCALAPPDATA 'video-cleaner'
    $ConfigFile = Join-Path $ConfigDir 'config.toml'

    # Everything there is to ask comes first, so that the rest can run unattended.
    if (-not $MoveFile -and -not (Test-Path $ConfigFile)) {
        $MoveFile = Read-Answer 'File from `video-cleaner export` on another machine (Enter: none)'
    }
    if ($MoveFile) {
        if (-not (Test-Path -LiteralPath $MoveFile -PathType Leaf)) {
            throw ("$MoveFile cannot be read. If it is on the NAS, open the NAS once in Explorer, " +
                'save the login, and run this script again.')
        }
        $MoveFile = (Resolve-Path -LiteralPath $MoveFile).ProviderPath
        if (-not $DataDir) {
            $DataDir = Get-DefaultDataDir
            $answer = Read-Answer "Folder for films in progress and finished ones (Enter: $DataDir)"
            if ($answer) { $DataDir = $answer }
        }
    }

    if (-not $SkipTools -and -not (Get-Command 'uv' -ErrorAction SilentlyContinue)) {
        Assert-Command 'winget' 'Install "App Installer" from the Microsoft Store.'
        Install-WingetPackage 'astral-sh.uv'
        Update-SessionPath
    }
    Assert-Command 'uv' 'Install it with: winget install --id astral-sh.uv -e (then open a new window)'

    Write-Step "Python $PythonVersion virtual environment"
    if (-not (Test-Path (Join-Path $RepoRoot '.venv\Scripts\python.exe'))) {
        Invoke-Native 'uv' @('venv', '--python', $PythonVersion)
    } else {
        Write-Step '.venv already exists'
    }

    Write-Step 'Installing locked dependencies (uv sync --frozen)'
    Invoke-Native 'uv' @('sync', '--frozen', '--python', $PythonVersion)

    if (-not $SkipTools) {
        Assert-Command 'winget' 'Install "App Installer" from the Microsoft Store.'
        Install-WingetPackage 'Gyan.FFmpeg'
        Install-WingetPackage 'MoritzBunkus.MKVToolNix'
    }

    if ($MoveFile) {
        Write-Step "Importing the work of the other machine from $MoveFile"
        $import = @('run', '--frozen', 'video-cleaner', 'import', $MoveFile, '--data-dir', $DataDir)
        if ($Library) { $import += @('--library', $Library) }
        Invoke-Native 'uv' $import
    }
    if (-not (Test-Path $ConfigDir)) {
        New-Item -ItemType Directory -Path $ConfigDir | Out-Null
    }
    if (Test-Path $ConfigFile) {
        Write-Step "Config: $ConfigFile"
    } else {
        Write-Step "Creating $ConfigFile from config.example.toml; edit the paths before the first run"
        Copy-Item -Path (Join-Path $RepoRoot 'config.example.toml') -Destination $ConfigFile
    }

    # Restrict the config to the current user, SYSTEM and Administrators (also on reruns, in
    # case the ACL was loosened). /inheritance:r drops inherited entries such as BUILTIN\Users.
    Write-Step 'Restricting config file permissions'
    $User = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    Invoke-Native 'icacls' @(
        $ConfigFile, '/inheritance:r',
        '/grant:r', "${User}:(F)",
        '/grant:r', '*S-1-5-18:(F)',
        '/grant:r', '*S-1-5-32-544:(F)'
    )

    Write-Step 'Running video-cleaner doctor'
    # A fresh winget install updates PATH only for new shells; the doctor also looks in the
    # default winget and MKVToolNix install locations, so it finds them anyway.
    & uv run --frozen video-cleaner doctor --config $ConfigFile
    $DoctorExit = $LASTEXITCODE
    if ($DoctorExit -ne 0) {
        Write-Warning "doctor reported problems (exit $DoctorExit). Fix them and rerun: uv run video-cleaner doctor"
    } elseif ($MoveFile) {
        Write-Step 'Ready. Start with: uv run video-cleaner start   (subtitles for new films: auth first)'
    }
    Show-LidWarning
    exit $DoctorExit
}
finally {
    Pop-Location
}
