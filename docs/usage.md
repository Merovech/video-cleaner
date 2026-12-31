<!-- TODO: when the project is complete, rewrite this document in the style of a man page
     (synopsis, options, exit codes) instead of a walkthrough. -->

# Using video-cleaner

video-cleaner re-encodes a video library to HEVC (x265) to reclaim space. It never modifies the
library itself: it reads originals from the NAS and leaves verified results in a local
`completed` folder, and you replace the originals yourself. For files that have no English
subtitle it can also find one and add it as a new track (see [Subtitles](#subtitles)).

## Setup

From the repository root on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

The script is safe to rerun. It asks for a file from another machine (press Enter if there is none;
see [Moving to another machine](#moving-to-another-machine)), installs `uv` if it is missing,
creates a Python 3.12 virtual environment, installs the locked dependencies (`uv sync --frozen`),
installs ffmpeg (`Gyan.FFmpeg`) and MKVToolNix (`MoritzBunkus.MKVToolNix`), copies
`config.example.toml` to `%LOCALAPPDATA%\video-cleaner\config.toml` if it is not there yet,
restricts that file to your user with `icacls`, and finally runs `video-cleaner doctor`. Programs are
installed through winget only; `-SkipTools` skips that.

The locked dependencies include `ffsubsync` (subtitle alignment), `faster-whisper` (for the
Silero speech detector that comes inside it, used to time subtitles) and `keyring` (credential
storage). The speech detector and the packages it brings add about 230 MB installed on Windows; its
model is part of the package, so nothing is downloaded when it runs. Nothing extra is needed for
them on Windows: `uv.lock` has prebuilt wheels for every compiled dependency on Python 3.12 (the
two pure-Python ones without a wheel, `auditok` and `srt`, are built by `uv` from source), and
`ffsubsync` finds `ffmpeg` because the tool puts the folder of the `ffmpeg` it located on the
`PATH` of the aligner it starts.

Edit `%LOCALAPPDATA%\video-cleaner\config.toml` before the first run (at least `library_root`,
`scratch_dir` and `completed_dir`), then rerun `uv run video-cleaner doctor`. To use OpenSubtitles
run `uv run video-cleaner auth` once (see [`auth`](#commands)); sidecar files and your own
subtitle folders work without it.

## Moving to another machine

The plan, the approved calibration, the subtitles that were found and the list of finished films can
be taken to another machine, so that it carries on instead of starting from nothing. The library
must be on the network, where both machines reach it.

On the old machine, while nothing runs:

```
uv run video-cleaner share //nas/share/video-cleaner-list
uv run video-cleaner export //nas/share/video-cleaner-move.zip
```

The first line is for two machines that are both to go on working (see
[Several machines on one library](#several-machines-on-one-library)); leave it out if the old one
stops for good.

On the new one, clone the repository, then, from its root:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
uv run video-cleaner start
```

`setup.ps1` asks for the file and for a folder for the films in progress and the finished ones. To
answer in advance: `-MoveFile FILE -DataDir FOLDER`.

- **The library.** The path it had on the old machine is tried first (`W:\movies`), then the share
  behind it, if that was a mapped drive. If the NAS asks for a login, open it once in Explorer and
  save the login. Under yet another path, give it with `-Library PATH`. An import is refused if none
  of the films is there with the size and time the old machine saw.
- **What arrives.** Everything `start` needs, so the plan stays accepted and the calibration
  approved; settings that differ from the defaults come too. A film that was paused starts over: what
  was encoded of it is in the scratch folder of the old machine.
- **What does not.** Films, logs and credentials. Run `uv run video-cleaner auth` on the new machine
  if it is to look up subtitles for new films.
- **The file** holds the names of your films. It is of no use after the import.
- **Nothing is replaced.** `export` never overwrites a file, and `import` is refused on a machine that
  has work of its own. A `config.toml` that is there is kept as `config-before-import-….toml`.
- **Without `share`** the machines do not know of each other: if both run, both encode the same films.
- **Room.** A film needs up to three times its size while it is worked on, and finished films stay in
  `completed` until you move them away. A run stops when a film would leave less than 10 GB free on
  the disk; the film is not lost, the next run takes it again.
- **A laptop** goes to sleep when its lid is closed, whatever runs. `setup.ps1` says how to change
  that, but changes nothing itself. Keep it on mains power.

## Several machines on one library

```
uv run video-cleaner share //nas/share/video-cleaner-list
```

Run this once on each machine, first on the one that has done the work so far; a machine that is set
up with `import` gets it from the `export`. The folder is on the network, outside the library, and is
made if needed. From then on the machines divide the films among themselves:

- **A film belongs to the machine that takes it first, for good.** It is taken before anything of it
  is copied, so its copy is only ever on one disk. A machine that is stopped, switched off or fails
  at a film keeps it, and carries on with it when it runs again. The others take films that nobody
  has.
- **What was begun before `share`** (paused, copied ahead) and what is finished belongs to the
  machine that did it. A film that waits to be tried again belongs to it only if its copy or
  encoded pieces are still there; otherwise any machine can take it. If another machine had taken
  such a film already, it is left to that one, and its copy is removed from scratch here.
- **`status`** lists the machines, with how many films each has taken and finished. Which films are
  finished is known to all, but the finished files stay on the machine that made them, and so do its
  `report` and manifest.
- **A machine that is gone for good** still has the films it had not finished. `release NAME`, on
  another machine, gives them back. Do not use it for a machine that is only switched off: two would
  work on the same film.
- **Without the folder nothing starts.** If it cannot be reached, a run finishes the film it is
  working on and stops, as nobody can tell which film is free.
- Films are told apart by file name and size, so the library may have another path on each machine.
- To work alone again, remove `shared_list_dir` from `config.toml`.

## Daily routine

```
uv run video-cleaner start --until 07:00
```

That is all of it, every night, attended or from the task scheduler. `start` goes through the steps
below, and the next `start` carries on where the last one stopped:

1. **Check** the library, the output folders and the calibration.
2. **Survey** the library. A forced subtitle track is read from start to end only once per version
   of its file, so this takes seconds per hundred files after the first time. (When that read had a
   problem, a disk error or no end after ten minutes, it is repeated after a week.)
3. **Look up the subtitles** that are still wanted. A problem here (the service is down, the day's
   downloads are used up, the aligner does not start) is a `[WARN]` line, not a stop: files that
   still wait for a subtitle are left out and the others are encoded.
4. **Accept the plan.** `start` does not ask. It writes `plan.csv`, prints how the plan differs from
   the last accepted one (`Plan: 2 new (2 encode), 1 encode -> leave_alone; accepted, see ...`) and
   logs the same line. Look for new joins in it (the first plan names all of them): two films
   called "Part 1" and "Part 2" can be mistaken for one film in two files.
5. **Encode**, biggest expected saving first, until the queue is empty or the stop time comes.

It ends with what was done, the film it stopped in the middle of, how many files are left and which
one is next; `status` opens with the same facts, and with the reason when the last `start` or `run`
failed.

**Stopping.** At the time of `--until` (or after `--max-hours N`), and with Ctrl+C, everything ends
within seconds, whatever step is going on:

```
Paused: Heat (1995).mkv (61% encoded, stopped 2026-12-24 07:00); it is carried on with first. Queue: 212 files left
```

The next `start` begins with that film and encodes the rest of it. Nothing is asked twice: the CRF
that was chosen, everything that was encoded and the copy of the original are kept in scratch.
Three exceptions:

- What cannot be cut off is finished first: the delivery of a film into the completed folder (an
  instant when `scratch_dir` and `completed_dir` are on one drive, else a copy of the file) and a
  request to OpenSubtitles.
- Only MKV and MP4 films can be carried on with in the middle. Any other (AVI, for example), and the
  rare MKV or MP4 whose frames have no usable times, is encoded in one pass, from the beginning each
  time. If that is stopped a second time, the other films come first from then on. A film like this
  that takes longer than there is between start and stop time is never finished: give it a run
  without a stop time (`start --path <file>`).
- Changing `preset`, `crf_min`, `crf_max`, the approved calibration or the ffmpeg version makes the
  paused film start over, and so does a change of the original. The log says why.

A crash or a power cut costs at most the last two minutes of film. If no piece was finished yet, or
the film crashes at the same point again, the other films come first. See
[Stopping and carrying on](#stopping-and-carrying-on) for how it works and what is checked.

**The first time**, `start` also needs a calibration: it encodes three sample films at four CRFs,
shows the table and asks for the VMAF target and the highest CRF to use. So that a night started by
the task scheduler never waits for an answer, it first asks you to press Enter: within a minute at
the start, and within ten minutes once the samples are ready. Without that, or without a terminal,
it encodes nothing and exits 2; the samples are kept for the next `start` (or see `calibrate`
below).

`start` exits with 0 when it finished or stopped on time, 1 when there is a problem to fix (the
library is unreachable or empty, none of its files can be read, an output folder cannot be used, the
scratch disk is full), 2 when it refused to start and 130 after Ctrl+C.

### Step by step

Every step is also a command of its own, for a closer look or a review before anything is encoded.
`run` never accepts a plan itself: it refuses one that changed since you acknowledged it, or since a
`start` accepted it.

1. **`survey`**, and again after you add or replace files.
2. **`subs resolve`** looks up the wanted subtitles. It may run beside a `run`; a file whose
   subtitle is found meanwhile is left to the next one.
3. **`plan`, review `plan.csv`, then `plan --ack`.** The plan changes, and must be acknowledged
   again, whenever a survey decides differently or a subtitle is found, replaced, goes missing or
   ends up unavailable or unclear.
4. **`run --until 07:00`.** A queued file whose subtitle is still wanted is skipped and counted;
   `run --include-unresolved` runs those too, without a subtitle, and such a file then never gets
   one from this tool (see [Statuses](#statuses)).

## Commands

All commands are run as `uv run video-cleaner <command>` (or `video-cleaner <command>` inside the
activated virtual environment). `--help` works on every command.

| Command | What it does |
|---|---|
| `doctor` | Checks the environment and prints one line per check: `[ OK ]`, `[WARN]` (informational check failed) or `[FAIL]` (required check failed). Also prunes old run logs. Exit code 0 when all required checks pass, 1 otherwise. |
| `start [--until HH:MM] [--max-hours N] [--path X]` | Everything in one go: survey, subtitle lookups, accept the plan, encode; carries on where the last start stopped (see [Daily routine](#daily-routine)). `--path X` limits the lookups and encodes to that file or folder; the survey always covers the whole library. Refused while a `run`, `calibrate`, `subs resolve` or another `start` is running. |
| `export FILE` | Writes the plan and all progress to one new file, for `import` on another machine (see [Moving to another machine](#moving-to-another-machine)). Refused while anything else runs. Takes `--config`. |
| `import FILE --data-dir X [--library Y]` | Sets this machine up with such a file: writes the config, the state database and the subtitle cache. `setup.ps1` runs it for you. Refused, with nothing changed, if this machine has work of its own, if the library cannot be reached or is another one, or if the file is damaged. The same file a second time changes nothing. |
| `share FOLDER` | Lets several machines work on one library: from now on each film belongs to the machine that takes it (see [Several machines on one library](#several-machines-on-one-library)). Adds `shared_list_dir` to the config. Refused while a run is active. Takes `--config`. |
| `release MACHINE` | Gives back the films that another machine took and has not finished, for one that is gone for good. Takes `--config`. |
| `survey [--root X]` | Scans the library (or only folder `X`) read-only and probes every file (codec, resolution, bitrate, HDR, Dolby Vision, subtitles) and stores its OpenSubtitles movie hash. It also classifies each file's own subtitle tracks and stores a subtitle record (see [Subtitles](#subtitles)); for a forced-only English text track it reads the track with ffmpeg to count its cues, once per version of the file (again after a week when the read had a problem). Writes `survey.csv` beside the state database, with the extra columns `english_subtitle` (`embedded`: a full English track is there; `reclassified`: an English track marked forced is dense enough to count as a full one; `none`: no usable English track; `unclear`: see the `unclear` status below; empty: the file gets no subtitle record, for example it cannot be probed or has no video stream) and `subtitle_status` (the stored status, empty when there is no record). Refused while a `subs resolve` is running. |
| `plan [--ack] [--retry PATH]` | Dry run: decides per file what will happen (re-encode, remux, leave alone, skip and flag) and projects the savings. Writes `plan.csv` (with a `subtitle` column: each file's subtitle status) and `plan.hash` beside the state database. The hash covers the subtitle status, so it changes when a subtitle is found or a lookup ends. `--ack` acknowledges the plan last written (its hash must still match the current state). `--retry PATH` puts a file a run left alone or flagged back in the queue, and makes a paused one start over. |
| `calibrate --samples N` | Encodes N sample files at CRF 17/20/23/26, scores them with VMAF and writes `calibration.txt` beside the state database and side-by-side clips to `completed_dir\calibration`. |
| `calibrate --approve --vmaf-target X --crf-max Y` | Approves a VMAF target (`guard_mean_floor` to 100) and a CRF ceiling (`crf_min` to 51). A run uses these instead of the config's `vmaf_target` and `crf_max`. Refused until a `calibrate --samples` sweep has finished. |
| `run [--until HH:MM] [--max-hours N] [--path X] [--include-unresolved]` | Executes the acknowledged plan, one encode at a time, biggest expected saving first. Stops within seconds at `--until` or after `--max-hours`, in the middle of a film too; the next `run` carries on from there (see [Stopping and carrying on](#stopping-and-carrying-on)). Only one `run` or `calibrate` runs at a time. A queued file whose subtitle is still `wanted` is skipped (the summary says how many); `--include-unresolved` runs those files too, without a subtitle, and a file delivered that way is never looked up afterwards (see [Statuses](#statuses)). A file whose subtitle was found after the run started is also left for the next run (the summary says so; `plan` and `plan --ack` first). |
| `status` | Shows how the last run ended, what each machine has taken if several share the list, which film is paused and how far it is, how many files are left and which is next (or which one is in progress), the number of files per status, how many files wait on subtitles, whether the plan is acknowledged (and still matches) and the calibration approved, and the last 10 events. |
| `auth [--status] [--clear]` | Stores the OpenSubtitles API key, username and password. It prompts for the three values with hidden input (no value is accepted as an option or an argument), keeps them in the Windows Credential Manager through `keyring` (or, when the system has no usable keyring, or only a `keyrings.alt` backend, one named as plain text, or a chain containing one, in `%LOCALAPPDATA%\video-cleaner\credentials.json`, which only your user can open) and forgets the cached login token. Codes a terminal adds by itself (focus lost or gained, the marks around a paste) are dropped; any other control character in a value is refused and nothing is stored. `--status` prints one `[ OK ]` / `[WARN]` line per name saying whether it is set, never a value. `--clear` deletes all four stored names. A store that cannot be read or written gives a `[FAIL]` line naming the kind of error (never a value) and exit code 2. `VC_OPENSUBTITLES_API_KEY`, `VC_OPENSUBTITLES_USERNAME` and `VC_OPENSUBTITLES_PASSWORD` override what is stored. `--status` and `--clear` together are refused. Takes `--config`. Without stored credentials `subs resolve` still uses sidecar files and your local folders and leaves the other files `wanted`. |
| `subs resolve [--limit N] [--until HH:MM] [--path X]` | Looks up a subtitle for every file whose subtitle is `wanted` (sidecar, local folders, then OpenSubtitles; see [Where subtitles come from](#where-subtitles-come-from)), biggest expected saving first, under its own lock (only one at a time). `--limit N` attempts at most N files this time; `--until HH:MM` starts no new file after that time of day (it rolls to tomorrow when the time has passed); `--path X` only looks at that file or folder (a part of a multi-part film selects the film). At the start it checks that the cached file of every found subtitle (of files no run has delivered, is working on or has decided on, and within `--path`) is still there and unchanged, and sends a missing or changed one back to `wanted` (see [The cache](#the-cache)). A film with a candidate to check has its audio read first, unless its speech data is already saved (see [Where subtitles come from](#where-subtitles-come-from)). It prints one line per file, then `Subtitles: found N, unavailable N, deferred N (allowance), skipped N`, then `Finished` or `Stopped: <reason>`. Running out of the day's allowance, `--limit`, `--until` and Ctrl+C are normal stops; exit code 1 means a problem to fix (the cache folder is not writable, has too little room for reading a film's audio or overlaps a video, or OpenSubtitles failed for three files in a row); 2 a refusal, before anything is looked up (no state database, another `subs resolve` active, a bad option or setting, a cache folder that overlaps the library, a credential store that cannot be read, ffmpeg, ffprobe or mkvmerge not found, or ffsubsync or the speech detector not usable: ffsubsync is started with `--help` and the detector with `--check` (it loads its model) first, with or without credentials, so a broken install reads no audio and costs no download); 130 Ctrl+C. Takes `--config`, `-v`, `-q`, `--log-file` and `--progress` like `run`. |
| `subs status` | Shows the number of subtitle records per status, the OpenSubtitles downloads left and when they renew (UTC), the files waiting on subtitles and how many wanted subtitles are not looked up because a run has delivered, is working on or has decided on the file. It reads the database only: it does not look at the cache folder. Takes `--config`. |
| `subs retry --path X` | Makes the `unavailable` or `unclear` subtitle of file `X` (or of any part of a multi-part film) `wanted` again, forgetting which candidates were tried, resetting the per-file download count and deleting the film's saved speech data, so the next `subs resolve` starts afresh and reads the audio again. It says how many of the remembered candidates are still kept in the cache and are re-checked without a download; it does not look anything up itself. Any other status, or a path with no surveyed file or no subtitle record, is refused (exit code 1, nothing changed); no state database or a configuration error is exit code 2. Takes `--config`. |
| `report [--output FILE]` | Writes the results so far to `report.csv` beside the state database (or `FILE`) and prints a summary, including how many subtitles were added and, for every manifest entry, whether its original(s) are still unchanged (run it before overwriting originals). `report.csv` and `manifest.csv` have a `subtitle` column: the track title of the subtitle muxed in (`English (OpenSubtitles)`, `English (local file)` or `English (sidecar)`), empty when none was added. |

**Current state:** every command works, including the subtitle commands (`auth`,
`subs resolve | status | retry`), the subtitle columns in the CSV files and the subtitle step of
`run`; see [Subtitles](#subtitles). `run` searches a CRF per file (3 sample
windows of 30 s and the 4 windows of 20 s of the quality guard, encoded at CRF 20 and 24 and scored
with VMAF, interpolated to the approved VMAF target and clamped to `crf_min`..the approved
`crf_max`), leaves the file alone when the projected saving is under `min_saving`, encodes, muxes,
scores the guard's 4 windows of the finished film against the original (the quality guard) and
verifies the output. When the guard would refuse its windows at the CRF found for the target, the
search lowers the CRF until it passes them; the log then says `lowered from N for the quality guard`.
`calibrate --samples` reads the sample files from the
library directly and read-only.

`start`, `survey`, `plan`, `calibrate`, `run` and `subs resolve` take `--config PATH` (default
`%LOCALAPPDATA%\video-cleaner\config.toml`), `-v`/`--verbose` (repeat for more console logging) and
`-q`/`--quiet` (warnings only) and `--log-file PATH` (this run's log goes there instead of
`log_dir`); `doctor`, `status`, `report`, `auth`, `subs status` and `subs retry` take `--config`
only.

`start`, `survey`, `calibrate`, `run` and `subs resolve` also take `--progress auto|rich|plain`. The default, `auto`, shows
a live in-place progress line (spinner, stage, bar, percent, fps and ETA) when the output is an
interactive terminal, and plain lines every `plain_progress_s` seconds otherwise (a pipe, a file,
a scheduled task). `rich` always draws the live line, even when the output is piped, which only
looks right if the program reading it is a terminal; `plain` always writes plain lines, which
suits logs. Git Bash's default console often is not detected as a terminal, so use `--progress
rich` there, or run from Windows Terminal or PowerShell.

Console lines the tool writes about its own work start with a level tag: `[ OK ]` (green),
`[INFO]` (white), `[WARN]` (yellow), `[FAIL]` (red) or `[VERB]` (grey, the detail `-v` adds);
only the text inside the brackets is coloured, and colour is dropped when the output is not a
terminal. A file's closing line is `[ OK ]` when it completed, `[WARN]` when it was flagged or must be retried and `[INFO]` when it
was left alone. While the live bar is up, these lines appear above it. The plain progress lines
carry the tag and a time (`[INFO] 07:30:05 encode ...`) and include a "still working" line
every `heartbeat_s` seconds for tools that report no percentage; the live bar has a spinner
instead and prints none. The run log file keeps its own, more detailed format.

Exit codes: 0 success, which includes a stop at the stop time; 1 a run that stopped (scratch full, library or shared list unreachable, ...) or a
failed required `doctor` check; 2 a refusal (plan not acknowledged, calibration not approved,
an output overlapping the library, another run active, no state database yet, a stored calibration
that cannot be read), a configuration error or a calibration that failed (nothing to sample, an
encode, probe or VMAF error, an unusable scratch folder); 130 interrupted with Ctrl+C. `subs
resolve` and `subs retry` have their own meanings for 1 and 2; they are listed in the table above.

`doctor` checks: Python 3.11 or 3.12; ffmpeg found and built with `libx265` and `libvmaf`
(`hevc_nvenc` is informational); ffprobe and mkvmerge found; `ffsubsync` runs
(`python -m ffsubsync.ffsubsync --help` with this Python, started the way the aligner is, from a folder of its own; required, and a failure says to run
`uv sync` or `uv pip install ffsubsync`); the speech detector loads its model
(`python -P -m video_cleaner.subtitles.vad_worker --check`, started with the detector's
environment, from a folder of its own, within 60 s; required, and a failure other than a timeout
says to run `uv sync`); an NVIDIA GPU visible
(informational); free space on the scratch drive (a failure at 10 GB or less, which a run leaves
free; less than `scratch_cap_bytes` is a warning); `library_root`
readable; the state database, log folder, subtitle cache, `completed_dir` and `scratch_dir` neither
inside the library nor containing it ("library overlap"); the shared list reachable, if this
machine uses one; `completed_dir` and `scratch_dir` writable
(a missing one is reported as "does not exist (will be created)"; `doctor` creates nothing), and the
same for `subtitle_cache_dir`, which is informational because only `subs resolve` needs it; the
config file not readable by other users (informational; it looks for the well-known English
principal names `Everyone`, `BUILTIN\Users` and `NT AUTHORITY\Authenticated Users` in the `icacls`
output, so it misses a localized Windows or an ACE for another account, and it is no proof of
privacy; `setup.ps1` restricts the file with `icacls` regardless); the `keyring` backend in use
(informational): the line names the backend class, and when the library found no usable one (its
"fail" or "null" backend, a `keyrings.alt` one or one named as plain text, a chain containing
one, or none) it is a `[WARN]` saying that credentials are then kept in the owner-only
`credentials.json`, or, without `LOCALAPPDATA`, can only come from the `VC_OPENSUBTITLES_*`
variables (this check only asks which backend is in use; the credentials check below looks the
values up to see whether they are set and never prints one);
the OpenSubtitles credentials set (a warning, not a failure, when they are missing); and, when the
fallback `credentials.json` exists, that other users cannot read it (informational; the same
check as for the config file, with the same limits; the file is created owner-only regardless). Tools are found through `VC_FFMPEG` / `VC_FFPROBE` / `VC_MKVMERGE`, then `PATH`,
then the default winget and MKVToolNix install folders.

## Run model

1. **Originals are read from the NAS** and copied to local scratch; the next file is prefetched
   while the current one encodes. The tool never writes to, renames or deletes anything under
   `library_root`.
2. **Finished files go to the local `completed` folder**, mirroring each original's relative
   path, together with `completed/manifest.csv`. The manifest lists, per finished file, the
   original path, the completed path, both sizes, the verification and VMAF results, and the
   original's size and modification time as recorded at copy time. A file is kept only if it is
   at least 10% smaller and passes the VMAF guard; otherwise the original stays as it is.
3. **You overwrite the originals on the NAS yourself**, normally at the end of each night, using
   the manifest: it says which originals to remove and which file to place (one-to-one is not
   guaranteed: an MP4/AVI that is re-encoded becomes `.mkv`, multi-part movies become one
   file). Before overwriting, check that the original still has the size and modification time
   in the manifest; if not, the result is stale and must not replace it.
4. **Take a TrueNAS snapshot before every third overwrite session.** Snapshots keep the
   replaced originals' space until they are destroyed, so the saving is realised only after
   old snapshots are deleted.
5. **`run` is refused until a `plan` has been acknowledged and the calibration approved.**
   The acknowledgement covers the plan as it was reviewed: after any re-survey, after a run
   found a changed (stale) original, or after a subtitle was found or went stale, run `plan`,
   review it and `plan --ack` again. (`start` accepts the plan itself and reports what changed;
   the calibration has to be approved either way.) The approved
   `vmaf_target` and `crf_max` override the config values for every run.
6. **One `start`, `run` or `calibrate` at a time.** A second one is refused (exit 2) with the process ID of
   the one holding `video-cleaner.lock` beside the state database. The lock is released by the
   operating system when the process ends, so a crash never leaves it stuck.

7. **Low impact.** ffmpeg, ffprobe and mkvmerge run at below-normal priority, so the PC stays
   usable, and Windows is kept from sleeping while `start` or `run` works (the normal power settings
   return when it ends).

### The manifest and the completed folder

`manifest.csv` accumulates: every run appends the files it delivered, and rows are never removed
except to repair an interrupted delivery (see below). `original_mtime` is the original's
modification time as a float of seconds since the epoch (what `os.stat` reports), so compare it
numerically, not as a date string. `video-cleaner report` does this check for you: it prints
`yes`/`no`/`unknown` per completed file and writes it to the `original_unchanged` column of
`report.csv`; only a `yes` file may replace its original(s). After you have overwritten the originals of some rows on the
NAS, you may move or delete those completed files; the rows can stay (a row whose file is gone is left as
history, even after you overwrite the original and re-survey it) or you can archive the manifest and start a
new one between runs. `completed_dir\calibration` holds calibration clips for viewing only:
never copy it to the NAS.

A file is delivered as `<name>.mkv.part`, its manifest row is written, and only then is it
renamed to `<name>.mkv`; a rename never replaces an existing file. If a run is killed in
between, the next run finishes the rename, drops a row that has no file at all only if that
original's record was left unfinished, removes a
`*.mkv.part` that has no row, and marks the file completed when its delivered output is complete.

### Scratch

All scratch work goes to `scratch_dir\.video-cleaner`, a folder the tool creates with a marker
file. Only that folder is swept and counted toward `scratch_cap_bytes`, so `scratch_dir` may be a
shared folder; a dedicated folder is still recommended.

Everything in that folder is removed when a file is done and at the start of the next run, except:

- the encoded pieces of a film that is to be carried on with (`work-<id>\pieces`, see below);
- the copy of an original whose film is not done with: it was stopped, it is to be tried again, or
  it was copied ahead and its turn has not come. The copy goes once the film is completed, left
  alone or flagged.

Both count toward the cap. When there is no room for something else, the copies kept for later are
removed first, and when scratch is full none stays.

A small `.json` file beside each copy holds the size and modification time of the original and the
SHA-256 of the copy. Before a copy is used again it is read in full and compared with these (some
40 seconds for 55 GB on an NVMe drive); one that is damaged, or of another version of the
original, is made again. The encode is compared with this copy later on, so damage has to be found
here.

### Stopping and carrying on

A film is encoded in pieces of two minutes, each a small file in scratch, with a `checkpoint.json`
beside them. When the film is carried on with:

- The original must still have the same size and modification time. Its copy in scratch is checked
  (see above) and used again; without one, the original is copied from the library again.
- Every finished piece must hold exactly the frames that the original has at that place, and the
  last one must decode without an error. A damaged piece and everything after it is encoded again.
- The encoder starts at the first frame that is missing.

At the end mkvmerge joins the pieces and gives every frame the time it has in the original. (This is
done for every MKV and MP4 with usable frame times, stopped or not. Before, a film whose picture
starts a little after 0 could end up with its sound out of step by up to that much.) Such a film has
to pass every check that others do, and these:

- The output has exactly as many frames as the original shows, each at its time (to 3 ms), and every
  audio track starts when it did (to 20 ms).
- If it was carried on with, the quality is measured at each of those points, 20 seconds from just
  before it, on top of the usual windows. A window below `guard_worst_floor` is encoded once more
  without a stop, and may not be worse than that by more than 1 VMAF point.

If one of these fails after the film was carried on with, the pieces are thrown away and the film
starts over; that counts as one of its three attempts. A stop never counts as an attempt.

An MP4 is first remuxed to MKV as a whole, which takes up to a minute or two and the size of the film
in scratch: mkvmerge shifts the tracks of an MP4 depending on which of them it is given, and this
way picture and sound come from the same file. An MP4 that was cut without encoding it again can
hold a few seconds from before the cut that players skip. That part of the picture is left out, but
mkvmerge keeps the sound of it.

A paused film always comes first, so a run has to be long enough to get further with it: it checks
the copy, reads its frame times and checks the finished pieces before it encodes on.

### Reruns

Reruns skip files that are already done: state is keyed by path, size and modification time.
An overwritten original is seen as already HEVC and left alone only after a re-survey (which
also requires `plan` and `plan --ack` again); until then the old record stays completed.

A run can also decide to leave a file alone or flag it (projected saving below `min_saving`,
quality guard or verification failure, output name collision). A re-survey of the unchanged
file keeps that outcome, so the next run does not repeat the same hours-long encode. To try such
a file again deliberately, run `video-cleaner plan --retry <path>` with the path as surveyed:
the file goes back to the status survey gave it (pending for an encode or remux) and the next
`run` picks it up. A file whose size or modification time changed is planned afresh anyway.

A file that makes a run fail (a tool error or an I/O error on that file) is retried by the next
run; after the third such failure it is flagged instead, with the last error in its note.
`plan --retry` also resets that count. What was encoded before an I/O error is kept. After a tool
error it is kept if that was the film's first failure; otherwise the film starts over, because the
pieces may be what the tool cannot cope with. Stop conditions that are not the file's fault (scratch full, a tool
not found, the library or the manifest unreachable) do not count; if a film was in the middle of its
encode, it is paused and keeps what it has. If scratch is too full for it twice in a row without any
progress, the films that were not started yet come first.

## Subtitles

A file that has no English subtitle gets one: the tool finds a subtitle, checks it, and `run` adds
it to the MKV as a new track (original tracks never change). The work is split in two so that the
slow, quota-limited part does not hold up the encodes: `survey` decides which files need a
subtitle, `subs resolve` finds them (a few each day), and `run` muxes what has been found. See the
[daily routine](#daily-routine) for the order of the commands.

### Where subtitles come from

**In the file.** `survey` reads the file's own subtitle tracks. English is a track tagged `eng`,
`en` or `english`. A file that has one that is not marked forced needs nothing (`not_needed`), SDH
and hearing-impaired tracks included. A forced-only English track (only the signs and foreign
dialogue) does not count, unless it is a text track with at least `forced_full_cues_per_hour` cues
per hour of video: then it is a full track that was marked forced by mistake (`reclassified` in
`survey.csv`). A forced image track cannot be counted and stays forced-only. English only as
closed captions inside the video stream, or a subtitle track tagged `und` (undetermined language)
or with no language tag at all (when there is no English track that counts), makes the file
`unclear` (see below).

**Lookup order.** For a `wanted` file `subs resolve` tries these in turn and takes the first
candidate that passes the checks below:

1. **A sidecar file** next to the video: the same name (any case) plus an optional `.en` or `.eng`
   and one of `.srt`, `.ass`, `.vtt` (`Movie (2010).mkv` finds `Movie (2010).srt` and
   `Movie (2010).en.srt`). At most three are looked at, regular files only. It is only read.
2. **Your local folders** (`local_subtitle_dirs`, below).
3. **OpenSubtitles**, with the stored credentials: first a search by the video's movie hash (a hit
   says the subtitle was uploaded for this very file; its timing is checked like any other), and
   only when that gives nothing usable a search by title and year. Machine translations are left out. A result is skipped without a
   download when it is marked foreign parts only, was tried before, or (unless it is a hash match)
   does not match the file's title and year. A file whose name reads as a TV episode is searched
   by hash only. A multi-part film is not looked up at all (see `unclear`).

   The results of each search are tried in this order (each rule only settles what the ones above
   leave tied), so that fewer downloads are spent on subtitles that will be rejected:

   1. hash matches;
   2. human translations before AI translations;
   3. not listed with a frame rate other than the video's (a result that lists none counts as not
      different);
   4. the release name that shares more tags with the video's file name (source, resolution,
      codec, group and the like; the title and year do not count);
   5. listed with the video's frame rate;
   6. from a trusted uploader;
   7. most downloaded;
   8. not marked hearing impaired.

   The frame rate and file name are compared on your machine: the search sends the movie hash, or
   the title and year, and the language, never the file name. A file named only `Title (2010).mkv`
   has no tags, so rule 4 changes nothing for it.

Every candidate, wherever it comes from (a hash match included), goes through the same checks: it
must be plain-text subtitles (SRT, WebVTT or ASS/SSA, recognised by content), at most
`subtitle_max_bytes` and at least `subtitle_min_cues` cues, and its text must look English. Then
`ffsubsync` aligns it to the film's speech data and the aligned timing is checked against that same
data (both below). The aligned result is read back and checked again: still English, at least 95%
of the cues kept, and not longer than the video allows (10% plus two minutes). A doubtful candidate
is rejected: a wrong subtitle is worse than none. What is kept is always the tool's own plain SRT
version of the accepted subtitle, never the file as received.

**Speech data** says where in the film someone is speaking. It is made when the film's first
candidate is about to be aligned (for an OpenSubtitles candidate, before the download), saved in the
[cache](#the-cache) and used for every candidate of that film.

- ffmpeg writes the video's first audio track to a temporary 16 kHz mono WAV, on the video's
  timeline (audio that starts late or has a hole gets silence there). It takes the front centre
  channel, where the dialogue is, when the track's channel layout name has one among other channels
  (`3.0`, `4.0`, `5.1`, `7.1` and the like); otherwise (mono, stereo, `2.1`, `quad`, no layout
  reported) all channels mixed to one, called the downmix below. When the centre channel has speech
  in under 1% of the film, the audio is read once more as a downmix. This reads through the whole
  video, from the library, read-only.
- The Silero voice detector (the model inside `faster-whisper`, run on the CPU, in a process of its
  own) listens to the WAV.
- The data is usable only if it covers at least 98% of the video's duration and has speech in at
  least 1% of it. A video with no audio track, or one whose audio ffmpeg read without reporting an
  error but which fails that rule, becomes `unavailable` (`timing cannot be checked: ...`). A read
  or a detection that fails leaves the file `wanted` (see [Statuses](#statuses)).
- A video that claims to be longer than 12 hours is not read and becomes `unavailable` the same
  way. The WAV is cut off a little past the claimed duration (2% and 5 s), so a damaged file cannot
  fill the cache drive with it.

**Alignment.** `ffsubsync` gets the speech data as its reference (it does no voice detection of its
own) and finds a shift and, if needed, a frame-rate change. The alignment is rejected when it fails,
reports no usable numbers, shifts by more than `align_max_offset_s` (or lands on that limit) or
changes the frame rate by more than `align_scale_tolerance`. Its score is not used.

**Timing check.** `ffsubsync` returns a best fit even for another film's subtitle or one made for a
different cut, so the aligned cues are then compared with the speech data, as they are (no further
search for a better timing; a cue counts for at most 10 s).

- The correlation (Pearson) of "someone is speaking" with "a cue is shown" must be at least
  `align_min_correlation`.
- The film is cut into 6 equal parts. A part with at least 5 s of cue time is readable: the tool
  finds the shift of up to 60 s either way that fits that part best. The part agrees when that
  shift is at most 1 s. It dissents when the shift is over 1 s and clearly the best one (at least
  1.2 times as strong as any more than 3 s away from it). At least 4 parts must be readable and
  none may dissent.
- How many readable parts must agree depends on the audio listened to: with the centre channel all
  but at most one, with the downmix (music and effects are mixed in) all of them.
- A part with less than 5 s of cue time is accepted only if it has speech in under 2% of it (a
  stretch without dialogue); otherwise the subtitle lacks lines where people talk and is rejected.

The run log has the reason for every rejection by the alignment or the timing check, and for every
accepted alignment the offset, frame-rate scale, correlation, parts agreeing, empty and dissenting,
and the audio source (`centre channel` or `downmix`).

**Local folders.** Put subtitles you already have in one or more folders and list them:

```toml
local_subtitle_dirs = ['D:\subs', 'E:\more\subs']
```

`subs resolve` indexes them each time and prints how many files it found. They are searched to
8 folder levels (at most 100,000 entries), and links and junctions found while listing are skipped
(and a file that turns into a link before it is read is refused). A `.srt`, `.ass`, `.ssa` or
`.vtt` file is listed by its name. Downloaded subtitles often lose their extension to a release
tag (`Title (2010).en.264-GRP`), so a file with any other name is opened and listed if its content
is a subtitle in one of those formats. Never listed that way: unfinished downloads and backups
(ending `.part`, `.partial`, `.crdownload`, `.download`, `.!ut`, `.!qB`, `.tmp`, `.bak`, `.old`,
`.orig`, `.disabled` or `~`), copies (`Title.srt.1`, `Title.srt.txt`, `Title.srt (1)`), and files
ending `.nfo`, `.idx`, `.jpg`, `.jpeg`, `.png`, `.gif`, `.zip`, `.rar` or `.7z`. If more than 2,000
files would have to be opened, no local subtitle is used in that run (a warning says so), so point
`local_subtitle_dirs` at folders that hold subtitles.

The subtitle is matched by name, and a library file's name and a subtitle's name are read the same
way. With the year in brackets, the title is everything before it, as written
(`Title - Second Part (2010)`; a leading site or picture-size tag such as `[1080p]` or
`www.site.com -` is dropped). An edition written before the year (`Title - Director's Cut (2010)`)
is therefore part of the title, and that subtitle does not match the plain `Title (2010)`.
Any other name is read as a release name (`Title.2010.1080p.BluRay.en`). For a library file, the
folder's name also fills in a missing year when its title is the same, or gives the whole title and
year of a generic name such as `movie.mkv`. A subtitle matches when its year is the same and its
title is near-identical, when the years differ by one and the title is closer still, or, when
either side has no year, when the title is near-exact. A match counts only if it is clearly the
best one; two similar candidates are ambiguous and both ignored (so are two copies of the same
film's subtitle in different folders). Ignored as well: names that read as TV episodes or give no
title, names tagged with a language other than English (`fr`, `spa`, `pt-BR`, `en.fr`; a `hi` tag
means hearing impaired, not Hindi), empty files, files above `subtitle_max_bytes`, links and anything that is not a regular file. A name
with no language tag is kept; its text is checked for English like any other.

### Statuses

Each video has one subtitle status (`subs status` counts them; `plan.csv` and `survey.csv` show
them):

| Status | Meaning | What you do |
|---|---|---|
| `wanted` | No English subtitle in the file; the lookup has not finished. Also the state of a file whose lookup stopped early: no credentials, login refused, allowance spent, OpenSubtitles failing, cache folder not writable or too full for the audio, or the audio could not be read or listened to this time (`the audio could not be read: ...`; counted as skipped, and the job goes on). Its reason says which. A film whose audio read keeps failing stays `wanted` and is read again on each `subs resolve` that has a candidate for it. | Run `subs resolve`; `auth` if credentials are missing; for a read that keeps failing, look in the run log. A queued `wanted` file is deferred by `run` unless you pass `--include-unresolved`; a file delivered that way is never looked up afterwards (`subs resolve` skips it and `subs status` counts it as already delivered, `plan --retry` refuses a completed file), so it only gets a subtitle after you have replaced the original with the result and surveyed again. |
| `found` | A subtitle was accepted and is in the cache. The file is planned as a remux (or an encode) that adds it. | Review the plan, `plan --ack`, `run`. |
| `not_needed` | The file has a full English track. Nothing is added. | Nothing. |
| `unavailable` | The lookup finished and nothing passed, or the film's timing cannot be checked (`timing cannot be checked: ...`: no audio track, a claimed duration over 12 hours, or audio that ffmpeg read without reporting an error but that covers under 98% of the video or has speech in under 1% of it; the same shortfall with errors from ffmpeg leaves the file `wanted`). Otherwise the reason says what each source did, and a file that used up `subtitle_candidates_per_file` downloads says so. The file is not retried by itself and a re-survey keeps the status. | Nothing, if you can do without: the file is encoded or left alone as planned, with no subtitle. To try again put a subtitle beside the video or in a local folder, or loosen an alignment setting (`align_max_offset_s`, `align_scale_tolerance` or `align_min_correlation`; the other rules of the timing check are fixed), then `subs retry --path` and `subs resolve`. Neither a subtitle nor a setting changes a film whose timing cannot be checked, but reading it again can: `subs retry --path` deletes any saved speech data and the next `subs resolve` reads the audio again (when it has a candidate to check). Do that if a network share may have dropped during the read without ffmpeg reporting it. |
| `unclear` | The tool cannot tell whether the file needs one: a subtitle track tagged `und` or with no language tag, English only as closed captions, or a multi-part film. | See below. |

A track tagged **`und`**, or with no language tag at all, flags the file (unless the file has an
English track that counts): the survey cannot know whether the track is English, so it
puts the file in the plan as `flag` (never touched) instead of searching, and the survey may flag
more files than you expect. To see them, open `survey.csv` and filter `english_subtitle` or
`subtitle_status` on `unclear`; the `reasons` column says `subtitle track with no language tag
(stream N)` or `English only as closed captions (...)`, and `plan.csv` shows them with the action
`flag`. Look at the track in a player. If it is English, retag it yourself (the tool never changes
the library), then `survey` again: the file becomes `not_needed`. If you want an English track
anyway, run `subs retry --path` and `subs resolve` (before the next `survey`: a survey classifies
the tracks again and sets the file back to `unclear`). When a subtitle is found, the new English
track is added beside the `und` track and the file leaves the flagged state; if nothing is found
it stays flagged.

A film made of **several parts** that the plan joins into one file gets `unclear` from the lookup
with a reason that starts `multi-part film`: finding a subtitle for the joined film would need the
parts combined, which is not supported yet, so no lookup (and no download) is made. Its plan is
unchanged and retrying it gives the same answer.

### Quota

OpenSubtitles limits downloads: 20 a day on a free account at the time of writing (the tool uses
whatever allowance the service reports). A download counts against it when the request reaches the service, whether or
not the subtitle is then accepted; a download that fails in a way that may have reached the
service is counted too.
No download is spent on a film whose audio cannot be used: its speech data is made before the first
download, and when that fails nothing is downloaded.
`subs resolve` checks the stored allowance before every file and stops as soon as it is used up
(`Stopped: quota exhausted until YYYY-MM-DD HH:MM UTC`); the files not reached stay `wanted` and the next day's
`subs resolve` resumes with them. `subs status` shows the downloads left and when they renew. The
allowance renews daily, at 00:00 UTC unless the service reports another time (the time stored is
never taken to be more than an hour past the next midnight UTC).

Besides the daily allowance each file has its own cap: `subtitle_candidates_per_file` (default 3)
downloads in total, counted across days. A file that reaches it becomes `unavailable` with the reason
"per-file download limit (N) reached"; `subs retry` resets the count and forgets which candidates
were tried. A download rejected at or after the alignment (`ffsubsync` failing, its offset or
frame-rate scale, the timing check, too few cues kept, or its length) is kept on disk as a `.dl.srt`
file, so after changing an alignment setting and `subs retry` it is checked again without a new
download; the retry message says how many are kept. A download rejected for its content (not English, not a subtitle) is not kept.

A refused login (wrong credentials, key revoked) turns OpenSubtitles off for the rest of that
`subs resolve` only: sidecar and local files are still used, the other files stay `wanted` with
the reason "OpenSubtitles login was refused this run", and the next `subs resolve` tries again.
When OpenSubtitles fails for three files in a row (the service not answering) the job ends with
`Stopped: OpenSubtitles is not answering` and exit code 1.

### What gets added to the MKV

When a file's subtitle is `found`, `run` adds exactly one new track to its MKV: language `eng`,
title `English (OpenSubtitles)`, `English (local file)` or `English (sidecar)`, with the default
and forced flags off, so players keep choosing audio and subtitles as before. Every original audio and
subtitle track (including an `und` one), the chapters and the attachments stay as they were. The
output is verified to hold exactly that one new track more.

- A file that is also re-encoded gets the subtitle in the same step. If its encode is not worth
  keeping (the projected saving is below `min_saving`, the quality guard fails, or the output is
  too large), a subtitle-only remux of the original is delivered instead.
- A file that needs no re-encode (already HEVC or AV1, 4K, small, low bitrate) becomes a remux whose only
  change is the subtitle. It is delivered even though the new file is slightly larger.
- An HDR, Dolby Vision, interlaced or multi-video-stream file, which a plan would otherwise flag,
  is remuxed with its video copied untouched when a subtitle was found.
- Before the video is copied, `run` checks that the cached subtitle is still there and unchanged,
  and copies it to the file's scratch folder for mkvmerge. If it is gone or changed, the file goes
  to retry, its subtitle back to `wanted`, and the plan changes (see [The cache](#the-cache)).

### The cache

Subtitles are cached in `subtitle_cache_dir` (default `%LOCALAPPDATA%\video-cleaner\subtitles`),
a folder that should be on a local drive (not enforced) and must not be inside the library,
contain it, or overlap a video. File names are
`<key>-<source>-<id>.srt`: `<key>` is 16 hex digits made from the video's path, size and
modification time, `<source>` is `sidecar`, `local` or `opensubtitles`, and `<id>` is 12 hex
digits taken from the subtitle's text (sidecar and local) or the OpenSubtitles file number.

Reading a film's audio needs room in this folder for the temporary WAV, about 115 MB per hour of
film, plus a 200 MB margin. Without it the job stops, as for a folder that cannot be written, and
the reason says how much room is missing (`... cannot be written (not enough room to read the
audio: N MB needed, M MB free)`).

A finished `.srt` that is already there for a candidate is reused as it is, without being aligned or
checked for timing again (only that it is still the tool's own plain SRT, looks English and is not
longer than the video allows), so a changed alignment setting does not judge it again.

Other files you may see there:

| Name | What it is |
|---|---|
| `*.dl.srt` | A copy of a candidate while it is aligned (any source), or an OpenSubtitles download kept after a rejection at or after the alignment (see [Quota](#quota)), so a retry can check it again for free. The accepted candidate's copy is removed; other kept downloads of the video stay (at most `subtitle_candidates_per_file` are kept, the oldest removed when another is added) until you delete them. |
| `*.aligned.srt` | The aligner's output; removed after use. |
| `<key>-speech.npz` | A film's speech data, about 45 kB per hour of film, saved when it is usable so that the audio is read once (saved data that is not usable for the video, by the 98% and 1% rule, is made again). `subs retry` deletes it; the tool does not otherwise. You may delete it: the audio is read again when a candidate needs it. |
| `.align-*` (folders) | Work folders of an alignment or an audio read (the temporary WAV, about 115 MB per hour of film); removed afterwards, and any a killed run left are swept at the start of `subs resolve`. Only folders that hold this tool's marker file (`.video-cleaner-align`) are swept, so an `.align-*` folder of another tool in the same place is left alone. |

The tool never deletes a finished `.srt` itself, not even when the video it belongs to has been
replaced or removed; clean those up yourself when you no longer need them. It is safe to delete
them: the next `subs resolve` (at its start) or `run` (when it reaches the file, before copying
anything) notices that the cached file of a `found` subtitle is missing or changed, and puts the
file back to `wanted`, remembering what was tried and how many downloads it used. A sidecar or
local subtitle is then read again for free; an OpenSubtitles one has to be downloaded again, which
costs a download from the day's allowance and counts toward the file's cap: if the file has
already used `subtitle_candidates_per_file` downloads, the lookup cannot download it again and the
file becomes `unavailable` (per-file download limit); run `subs retry --path` and `subs resolve`
then. The plan changes, so `plan` and `plan --ack` again. `survey`, `plan` and `subs status` do not look in the cache folder, so they report `found`
until one of those two commands has noticed.

### Security and privacy

- The OpenSubtitles API key, username and password (and the login token the service returns) are
  kept in the operating system's keyring (the Windows Credential Manager). Where the system has no
  usable keyring (or only a `keyrings.alt` backend, one named as plain text, or a chain
  containing one) they go to
  `%LOCALAPPDATA%\video-cleaner\credentials.json`, restricted to your user. They are never written
  to the state database, the logs (every credential the tool loads is masked in log lines and in
  tool output; the messages the tool prints itself contain none by construction), the plan and
  report files, or a command line: `auth` reads them with hidden input. Every program the tool
  starts (ffmpeg, ffprobe, mkvmerge, ffsubsync, the speech detector, and the start-up checks of the
  last two, `--help` and `--check`, that `doctor` and `subs resolve` make) is started without any
  `VC_OPENSUBTITLES_*` variable or any variable whose name contains `API_KEY`, `PASSWORD`, `TOKEN`
  or `SECRET`.
- The speech detector is a child process of its own (`video_cleaner.subtitles.vad_worker`, run
  with `-P`), so a crash or a hang in it does not take the job along, and it has a time limit. Its
  start-up check is the same program with `--check`. Both get the filtered environment above plus
  `HF_HUB_OFFLINE=1` and `ORT_DISABLE_TELEMETRY=1`. The model is a file inside the `faster-whisper`
  package, so nothing is downloaded, and the tool's code in the detector makes no network request
  (a test checks that its Python code attempts no connection; it cannot see native code). The tool
  sends no audio or speech data anywhere.
- `onnxruntime`, which runs the model, has Microsoft usage telemetry on by default. The tool sets
  `ORT_DISABLE_TELEMETRY=1` for the detector process and calls `disable_telemetry_events()`. On
  Linux builds the variable stops the built-in uploader (the vendor's statement, not verified
  here). The Windows wheel inspected (1.32.0) writes events to Windows' own event tracing instead,
  which the variable does not control: only non-essential events can be suppressed, a start-up
  event may still be written, and whether Windows sends anything follows the machine's
  diagnostic-data setting.
- Subtitles are untrusted input. Their size is checked before anything is decoded, only plain-text
  formats are read (nothing is evaluated), formatting is stripped and the result is written as the
  tool's own SRT, and no name or text from a server or a subtitle ever becomes part of a path
  or a command line (cache names are built from a hash and a number). File names, tool output and
  server text are shown on the console and in the logs with control, bidi and zero-width
  characters escaped.
- The tool's own requests go only to the domain in `opensubtitles_domain` (default
  `opensubtitles.com`) and its subdomains (for `onnxruntime`'s telemetry see above), over HTTPS, with a size cap on every reply. Each network operation has a
  timeout and a reply body has an overall limit of 120 s; name resolution (DNS) has no timeout of
  its own, and the connection and header phase is bounded only per operation. A login reply, a
  download link or a redirect that names any other domain is refused, so your credentials cannot
  be sent to another site. The system proxy (the Windows Internet settings, or `HTTPS_PROXY`) is
  used when one is set: the connection stays encrypted end to end, but a TLS-inspecting proxy
  whose certificate your machine trusts would see the credentials.
- Nothing is written to the library: sidecar and local subtitles are only read, and the cache
  folder is refused when it overlaps the library.

### Known limits

- TV is out of scope. A file whose name reads as an episode is never matched to a local subtitle
  and is searched on OpenSubtitles by hash only.
- A multi-part film gets no lookup (`unclear`).
- There is no speech-to-text fallback (Whisper) yet: a file whose status ends `unavailable` stays
  without a subtitle.
- English only: the language checks and the matching of embedded tracks assume English (see
  `subtitle_language`).
- Only the video's first audio track is listened to; when a candidate fails, no other track or
  channel is tried.
- The timing check's thresholds were chosen on a small set of real films with simulated bad
  subtitles. Audio in other languages than English is as good as untested.
- A subtitle that lacks its beginning or end is rejected only when the missing part has speech or
  is large. In trials with simulated cases some that lacked a sixth of the film passed, and a few
  that lacked a quarter.
- A subtitle made for a different cut of the film is not repaired.
- `forced_full_cues_per_hour` (default `150`) comes from measurements of one library: forced
  tracks of signs and foreign dialogue stayed under about 100 cues per hour, a silent film's
  intertitles reached about 185, and spoken dialogue 300 or more.
- A download that was counted but whose link fetch still fails after its retries is not tried
  again later: it costs one download and the candidate is remembered as tried.
- ffprobe, mkvmerge and the verification have no time limit, so a crafted file that makes one of
  them loop would hold `survey` or `run` until you stop it (Ctrl+C).
- Very long single-line output from a tool (for example an embedded subtitle track that is one
  huge cue) is held in memory before the output cap applies.
- With the `credentials.json` fallback, running `auth` while `subs resolve` is running can lose
  an update (the two read and write the whole file without a lock); run them one after the other.

## Settings

Settings come from the defaults, then `%LOCALAPPDATA%\video-cleaner\config.toml`, then environment
variables named `VC_<SETTING IN UPPERCASE>` (for example `VC_VMAF_TARGET=94`). Unknown keys are
an error. Use TOML literal strings (single quotes) for Windows paths. Environment variables such
as `%LOCALAPPDATA%` are not expanded inside the file, so a path override is written out in full
(for example `state_db = 'C:\Users\you\AppData\Local\video-cleaner\state.db'`).

`config.example.toml` holds only the three required paths; every other setting below is optional
and has the default shown. `align_min_score`, a setting of earlier versions, no longer exists: a
config file that still has it is refused as an unknown key.

| Setting | Default | Meaning |
|---|---|---|
| `library_root` | required | Library root, read-only (for example `'\\nas\media'`). |
| `scratch_dir` | required | Local working area; the tool works only in its `.video-cleaner` subfolder. A dedicated folder is recommended. |
| `completed_dir` | required | Local folder for finished files and `manifest.csv`. |
| `state_db` | `%LOCALAPPDATA%\video-cleaner\state.db` | State database. |
| `log_dir` | `%LOCALAPPDATA%\video-cleaner\logs` | Per-run log files. |
| `scratch_cap_bytes` | `2000000000000` (2 TB) | Maximum scratch use. A run also leaves at least 10 GB free on the disk, whatever this says. |
| `min_file_size` | `0` | Files smaller than this many bytes are not re-encoded (they can still be remuxed: as part of a multi-part group, or to add a found subtitle). |
| `bitrate_floor_kbps` | `2500` | Files whose overall container bitrate (video plus audio) is below this are not re-encoded. A placeholder you set in the config; calibration does not change it. |
| `vmaf_target` | `95.0` | VMAF the per-file CRF search aims for. Overridden by the approved calibration. |
| `crf_min` / `crf_max` | `16` / `24` | Clamp for the chosen CRF. `crf_max` is overridden by the approved calibration. |
| `guard_mean_floor` | `93.0` | Post-encode guard: minimum mean VMAF over its 4 windows. The CRF search keeps to it too. |
| `guard_worst_floor` | `88.0` | Post-encode guard: minimum worst-window VMAF. The CRF search keeps to it too. A placeholder you set in the config after reviewing the calibration table; calibration does not change it. |
| `min_saving` | `0.10` | Keep the output only if it is at least this fraction smaller. |
| `preset` | `slow` | x265 preset. |
| `heartbeat_s` | `15.0` | The console is never silent longer than this. |
| `plain_progress_s` | `30.0` | Progress line interval when output is not a terminal. |
| `log_file_level` | `DEBUG` | Level of the run log file (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |
| `subtitle_cache_dir` | `%LOCALAPPDATA%\video-cleaner\subtitles` | Local folder for the subtitles found for your files (see [The cache](#the-cache)). Refused (like every other output) when it is inside `library_root` or contains it. |
| `shared_list_dir` | none | Folder on the network where the machines that work on one library note who has taken which film; set by `share` (see [Several machines on one library](#several-machines-on-one-library)). |
| `local_subtitle_dirs` | `[]` | Folders searched for subtitles you already have (see [Where subtitles come from](#where-subtitles-come-from)): a TOML array of absolute paths (`['D:\subs', 'E:\more']`), or in `VC_LOCAL_SUBTITLE_DIRS` several paths separated by `;` on Windows. |
| `forced_full_cues_per_hour` | `150.0` | Cues per hour of video at or above which an English text track marked forced counts as a full subtitle rather than forced-only (more than 0). Tune it if your library has forced tracks with long foreign-language stretches. |
| `align_max_offset_s` | `120.0` | Largest shift in seconds the alignment may apply to a subtitle; an alignment that lands on this limit (within 0.05 s) is rejected as a cut-off search. |
| `align_scale_tolerance` | `0.05` | Largest frame-rate change the alignment may apply (the scale factor may differ from 1 by this fraction, `0` to below `1`). |
| `align_min_correlation` | `0.25` | Lowest correlation between the film's speech and the aligned cues that the timing check accepts (`0` to below `1`). On the films it was measured on, the lowest correct subtitle gave 0.31 and the highest of another film 0.15. |
| `subtitle_max_bytes` | `2000000` | A subtitle larger than this (a download, a sidecar, a local file, the aligner's output) is rejected; larger local files are not indexed. |
| `subtitle_min_cues` | `20` | A subtitle with fewer cues is rejected (`0` or more). |
| `subtitle_candidates_per_file` | `3` | How many OpenSubtitles downloads one video may use in total, across lookups (`subs retry` resets the count). |
| `opensubtitles_domain` | `opensubtitles.com` | The service's domain. The credentials and every download go only to this domain and its subdomains; a login reply, a download link or a redirect that names another domain is refused. Change it only if the service moves, and only to a domain you trust: it is the trust boundary. Two or more DNS labels, no scheme, port or path. |
| `opensubtitles_api_host` | `api.opensubtitles.com` | The API host used for the login. Must be `opensubtitles_domain` or a host under it, so changing the domain means changing this too. |
| `opensubtitles_api_path` | `/api/v1` | Path prefix of the API on that host (no query, no `..`). |
| `subtitle_language` | `en` | Language code asked of the service and accepted in its results (`en`, `pt-br`, ...). Matching of embedded tracks and local files is still written for English, and the timing check was measured on it. |

## Logs

Every run writes a DEBUG log file `run-YYYYMMDD-HHMMSS.log` to `log_dir`
(default `%LOCALAPPDATA%\video-cleaner\logs\`). Secrets are redacted. Failing ffmpeg and
mkvmerge invocations keep their stderr in a per-file log next to it. Run logs older than 30
days are archived, then the oldest until the run logs total at most 200 MB. Nothing is deleted:
each old log is added to a zip named for its month (`archive\run-logs-YYYY-MM.zip` under
`log_dir`) and removed from the folder only after the copy in the zip has been read back and
matches. A log that cannot be archived stays where it is. The archive is not pruned; delete old
zips yourself when you no longer need them. Other files in the folder are never touched.
`doctor` and `run` apply this retention; `doctor` prints how many logs it archived.

## Third-party licences

video-cleaner itself is MIT. It runs on these Python packages, with the licences their package
metadata declares (read from the packages installed on Windows, at the versions `uv.lock` pins;
where it pins another version of `av`, `numpy` or `pysubs2` for Python 3.11, both versions declare
the same;
this is a summary, not legal advice):

| Package | Licence | Note |
|---|---|---|
| `typer`, `rich`, `keyring`, `ffsubsync`, `faster-whisper` | MIT | Direct dependencies. |
| `numpy` | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | Direct dependency. The Windows wheel bundles OpenBLAS and LAPACK (BSD) and the GCC runtime library (GPL-3.0-or-later with the GCC runtime library exception, which permits this use). |
| `guessit` | LGPL-3.0-or-later | Direct dependency, **copyleft**. Used unmodified as a library (it reads titles and years out of file names); `uv sync` installs it from PyPI, nothing is copied into this repository. |
| `auditok` | GPL-3.0 | **Copyleft.** Installed because `ffsubsync` depends on it, but `ffsubsync` imports it only when run with an auditok voice detector; the tool gives it speech data, so it runs no voice detector and `auditok` is never loaded. |
| `faust-cchardet` | MPL-1.1 OR GPL-2.0-or-later OR LGPL-2.1-or-later | **Copyleft** (a choice of licences). Installed by `ffsubsync`, unmodified. |
| `tqdm` | MPL-2.0 AND MIT | **Weak copyleft** (file-level). Installed by `ffsubsync`, `faster-whisper` and `huggingface-hub`, unmodified. |
| `av` | BSD-3-Clause | Its wheels bundle FFmpeg libraries including `libx264` and `libx265`, which are **GPL**. Installed because `faster-whisper` requires it; loaded only in the speech detector's child process. |
| `ctranslate2` | MIT | Installed by `faster-whisper`. The Windows wheel also bundles NVIDIA's cuDNN (`cudnn64_9.dll`) and Intel's OpenMP runtime (`libiomp5md.dll`), which are under their vendors' own terms. |
| `onnxruntime` | MIT | Installed by `faster-whisper`; runs the Silero model (telemetry: see [Security and privacy](#security-and-privacy)). |
| `tokenizers`, `huggingface-hub`, `hf-xet`, `flatbuffers` | Apache-2.0 (`tokenizers` states no version) | Installed with `faster-whisper`. |
| `click`, `fsspec`, `httpx2`, `httpcore2`, `protobuf` | BSD-3-Clause | Installed with `faster-whisper`. |
| `anyio`, `h11`, `truststore` | MIT | Installed with `faster-whisper`. |

The other packages in `uv.lock` declare MIT, BSD, Apache-2.0, ISC, PSF-2.0 or 0BSD licences,
except `certifi` and `pathspec` (MPL-2.0), which only the development tools install. Those that only
other platforms install (the Linux keyring support: `secretstorage`, `jeepney`, `cryptography`,
`cffi`, `pycparser`; and `httpx2-jsfetch`, for WebAssembly) were not checked.

ffmpeg, ffprobe and MKVToolNix are separate programs that the tool starts as processes. It does
not bundle, link or modify them (`setup.ps1` installs them with winget); the licence of the build
you install applies to them.
