# Suite spec: app, chart engine, video downloader and library hygiene

Version 1.1 · 2026-12-13 · Status: **approved by Aaron 2026-12-10; library hygiene added and approved 2026-12-13** (tasks: Stage 5 in `tasks/plan.md`)
Related: `SPEC.md` (app + engine), `SPEC-archify-fixes.md` (code cleanup, running separately), `clonehero-video-downloader` repo (`README.md`, `SPEC-video-sync.md`).

## 1. Objective

One suite for Clone Hero songs. A session may use one program or several, all from the desktop app. User: Aaron only, one Windows 11 laptop.

| Program | Owns | Writes to |
|---|---|---|
| Desktop app (Electron) | Front door, stem player, job queue, review screens | Its own data folder and settings |
| Chart engine (`t2`) | Stems, analysis, piano notation, draft charts | Draft folder and its caches |
| Video downloader | Video, sync, `song.ini` upkeep, filing, duplicates, library repair, review, catalog, songbook | **The live song library (only writer)** |

Flow: engine → draft folder → Aaron edits in Moonscraper → **Finish** → downloader files it into the library and adds video.

Success means:
- **S1.** From the app, a YouTube link becomes a draft folder; after editing and Finish, that song loads in Clone Hero with audio on all stems and a synced video, with no terminal use.
- **S2.** From the app, Aaron can run every downloader mode on the whole library: add video, re-sync, screen videos, fix chart names, fill metadata, find duplicates, library report, review videos, convert static art, tidy review folders, build the catalog, make the songbook.
- **S3.** Every action that changes the library shows a preview first, changes nothing until confirmed, and can be undone.
- **S4.** The engine and downloader still run from their own command lines with the app closed.

## 2. How they connect

**Process boundary.** The app starts the engine and downloader as separate processes, each with its own Python environment. No program imports another's code. Their dependency pins differ, so merging environments is not planned.

**Job protocol.** One JSON object per line on stdout, extending what the engine already emits (`progress`, `stem`, `info`, `done`, `error`). Defined once, in task T24a, to cover both programs:

| `type` | Meaning | New? |
|---|---|---|
| `progress`, `stem`, `info`, `done`, `error` | As today | no |
| `plan` | One proposed library change (folder, action, old value, new value) | yes |
| `question` | A choice Aaron must make (for example an uncertain video match), with candidates | yes |

Rules:
- The first line states the protocol version. The app refuses a version it does not know.
- A downloader job never waits on keyboard input. It emits `question`, skips that song and carries on. Aaron's answers are sent as a follow-up job.
- Logs go to stderr or a run folder, never stdout. Cookie contents are never logged.
- Cancel stops the job without leaving a half-written file in the library.

**Handoff contract.** A *ready* folder is:
- `notes.mid` (or `notes.chart`), `song.ini` with artist and name, audio named per Clone Hero rules, album art if available;
- passing `scan-chart`, which the app runs at Finish (the checker lives in `transcriber-2/tools/scan`; the downloader checks files and `song.ini`);
- marked by Aaron pressing **Finish** (never automatically).

Drafts live in a configurable draft folder outside every library root. Filing **copies** the folder into the library. If a song with the same artist and name exists, the job emits a `question`; it never overwrites.

**Library safety.** Every library job is two runs: preview (default, writes nothing, emits `plan`) and apply (only the confirmed items). Writes are backed up and logged so they can be undone. `tools/run_library.py` already does this for video work. Chart renaming, metadata fill, duplicate moves, filing a new song, and the startup scan that deletes unsupported videos must be brought to the same standard before the app may call them. Static-art conversion and frame-rate repair back up the video before replacing or deleting it. Duplicates are report-only until the audio comparison is validated.

**Shared things.**

| Thing | Single owner |
|---|---|
| Stem separation | Engine, after T24 replaces StemKit's pipeline |
| Library naming, filing, video offset | Downloader (engine keeps its offset copy until compared) |
| Hand-set offset marks | Downloader, which also honours `backstagehero_sync = manual` |
| Library path, draft path, ffmpeg, yt-dlp, cookies file | App settings, passed to each job as flags |

Standalone runs keep their current defaults. The app uses a cookies **file**, because reading Chrome's cookies requires Chrome to be closed.

**Moving parts.** Added: downloader job interface, `plan`/`question` lines, draft folder, Finish action, library screens. Removed: StemKit's separate split pipeline (already planned), manual terminal runs.

## 3. Commands

App (repo root):

```bash
npm run dev
npm run typecheck
npm test
npm run dist:win
```

Engine (from `engine/`):

```bash
uv run t2 run <url|file|stems-dir> --out <dir>
uv run pytest
```

Downloader (its repo root):

```bash
.venv/Scripts/python.exe -m pytest
.venv/Scripts/python.exe tools/run_library.py            # preview
.venv/Scripts/python.exe tools/run_library.py --apply    # write, with backups
```

New, proposed: `.venv/Scripts/python.exe suite_job.py <action> --library <path> [--only <glob>] [--apply]`, speaking the job protocol. Actions: `file-song`, `add-video`, `resync`, `screen`, `fix-names`, `metadata`, `duplicates`, `report`, `undo`, `static-art`, `tidy-review-folders`, `catalog`, `songbook`, `dump-video`.

## 4. Project structure

- `transcriber-2/` keeps the app and engine. The protocol ADR goes in `docs/adr/`, TypeScript types in `src/shared/`, recorded fixtures with the app tests.
- `clonehero-video-downloader/` stays its own repo. New code goes in new modules (`suite_job.py` and helpers), not in `CH-VideoScript.py`, which is close to the size warning limit.
- The app finds the downloader through a setting holding its folder path.
- The app never calls `backstagehero-library-hygiene/`. Its code is copied into the downloader with its tests and MIT credit to jmb988/BackstageHero.

## 5. Code style

Follow each repo's existing style (`SPEC.md` §6; the downloader's current modules). Protocol lines use the engine's existing shape:

```python
def emit(**kwargs):
    print(json.dumps(kwargs), flush=True)
```

## 6. Testing strategy

- **Contract.** Fixtures recorded from real runs of both programs; app and Python tests both validate against them.
- **App.** Tests against a fake engine and fake downloader, including crash, cancel and unknown version.
- **Safety.** For each library action, on a temporary copy of sample songs: preview changes no file (hash compare); apply then undo restores every file byte for byte.
- **No prompts.** Every `suite_job.py` action completes with stdin closed.
- **End to end.** S1 on one real song into a test library (`M:\_Organized\Test`), then loaded in Clone Hero by Aaron.

## 7. Boundaries

**Always:** preview before writing; back up before changing a library file; keep each program runnable alone; one GPU job at a time.

**Ask Aaron first:** the first apply run against a real library from the app; adding a dependency; changing the protocol after T24a; pushing or merging.

**Never:** let the app or engine write into a library root; delete library files with no backup; file an unfinished draft; upload audio; commit cookies, audio or library paths holding personal data; run hygiene and downloader writes on the same library at once.

## 8. Library hygiene

Library hygiene is the BackstageHero fork. It joins the suite as a source of features, not as a second writer. Its window stays usable on its own until the downloader does the same jobs, then is retired.

| Job both programs do | Keep | From hygiene |
|---|---|---|
| Video search and download | Downloader | Compare the rejected-upload list and duration floor; port what is missing |
| Offset sync | Downloader | Honour its hand-set mark |
| Manual offset editing | Downloader data, app screen | Its slider as the design reference |
| Chart and file names; metadata fill | Downloader | Compare the two copies before U10 and U11 |
| Duplicates | Downloader | Report only |
| Unplayable or variable-frame-rate video | Downloader | Compare both repair paths in U13; back up before replacing |

| Hygiene-only feature | In the suite |
|---|---|
| Video review grid and flagged-list review | App review screen; "dump" goes through `dump-video` |
| Static album-art video conversion | `static-art`, with backup |
| Move old review folders out of the library | `tidy-review-folders` |
| Library enrichment (instruments, difficulty, high scores) | `catalog`; reads songs, writes only its own output |
| Karaoke songbook | `songbook` in the app, delivered last |
| Community offset sharing | Kept, off by default |
| Packaged exe and self-updater | Dropped |

## Phases

| Phase | What | When |
|---|---|---|
| P0 | Protocol covers engine and downloader (ADR + fixtures) | Inside T24a |
| P1 | App connected to engine | M4, as planned (T22-T28) |
| P2 | `suite_job.py`: filing and video actions, non-interactive | After M4 |
| P3 | Finish button, review list for `question` lines | After P2 |
| P4 | Remaining modes (names, metadata, duplicates, report, undo) with backups | After P3 |
| P5 | Hygiene features (§8), then retire its window | After P4 |

## Decisions (2026-12-10, Aaron)

- The three programs are one suite; the app is the front door.
- Only the downloader writes to the live library.
- A draft moves on only when Aaron presses Finish.
- The downloader stays in its own repo and runs as a separate process.
- The app offers **all** downloader functions, delivered over P2-P4.
- Design the connection in T24a now; add the downloader after M4.
- Code cleanup runs now, separately. Large app functions wait until after M4.
- Drafts go to `F:\transcriber-2\drafts` (default, configurable).
- The app writes to the test library (`M:\_Organized\Test`) until S1 passes, then `M:\_Organized\Songs`.
- A newly filed song gets a video search right away; an uncertain match becomes a `question`.
- Both copies of the audio offset code stay until a comparison shows they do the same job. P2 includes that comparison.

## Changes made to `SPEC.md` and the plan on approval

- §9: library management stays outside the engine, but the app calls the downloader for it.
- F3.5: the handoff is the contract in §2 above.
- T24a: protocol also covers `plan`, `question` and a version line.

## Decisions (2026-12-13, Aaron)

- Library hygiene is part of the suite.
- Its tools move into the downloader; the downloader stays the only writer.
- Community offset sharing is kept, off by default.
- The hand-set offset and duplicate-move risks are fixed now, ahead of the app work.
- The songbook is in the app, delivered last.

## Open questions

None as of 2026-12-13.
