# SPEC: clear the Archify warnings and recommendations

Status: carried out and merged into `t2/build` (2026-12-10). Aaron approved doing the cleanup that day.
Source: `.archify/architecture-transcriber-2-20261210-132027/diagnosis-{py,ts}/analysis/findings.json`, taken at `fe4ea2b`.

## 1. Objective

Bring the Archify analysis to **0 errors and 0 unaccepted warnings** without changing what the app or engine does, and settle the three recommendations. These are maintenance signals, not known bugs.

| | Errors | Warnings | Info |
|---|---|---|---|
| Python | 0 | 41 (all function complexity) | 99 |
| TypeScript | 1 (`components` <-> `lib` cycle) | 13 (12 complexity, 1 concentration) | 15 |

A complexity warning means complexity >= 25 or nesting >= 6. Target for each split function: complexity <= 24, nesting <= 5.

## 2. Recommendations

| Recommendation | Resolution |
|---|---|
| Fix the Icons cycle | Do it (phase 1). Move `components/Icons.tsx` to `lib/Icons.tsx` and update its importers. |
| Decide app/engine integration | Already decided: ADR-004 and M4 (T22-T28) make the app a thin client of `t2`. **No integration code here.** Only update `SPEC.md` §9 to say the app may call the CH library tool, which stays a separate codebase (Aaron's suite direction, 2026-12-10). |
| Split only high-traffic complex functions, tests first | Method for phases 2-4. Warnings not worth splitting are accepted with a written reason (§3). |

The two `mel_band_roformer.py` copies differ in one import line (`from .attend` vs `from models.bs_roformer.attend`). No action.

## 3. Disposition of every warning

**Split (production paths)**

| Phase | Area | Functions | Count |
|---|---|---|---|
| 2 | Chart readers | `charts/chart_reader.py` (`_drums`, `_frets`, `read_chart_file`), `charts/midi_notes.py` (`_drums`, `_frets`), `charts/midi_meta.py` `_read_vocals`, `charts/notes.py` (`_read_chart`, `_read_midi`), `data/chartio.py` (`parse_chart`, `parse_midi`) | 10 |
| 3 | Engine core | `overrides/apply.py` `_apply_tab_group`, `overrides/follow/api.py` `follow_tab`, `overrides/follow/metrics.py` `part_metrics`, `overrides/tab.py` `choose_track`, `pipeline.py` `assemble`, `gate/hygiene.py` `check_hygiene`, `schema/io.py` `_build`, `tempo/scale.py` `regrid_chart`, `transcribe/strum_guitar.py` `transcribe` | 9 |

**Accept, with reason**

| Items | Count | Reason |
|---|---|---|
| `engine/scripts/r18b_*` | 2 | One-off experiment scripts |
| `t2/bench/*` | 10 | Measurement code behind recorded results; R13, R15 and R22 are still open. Revisit after Checkpoint 2. |
| `data/ch_index.py` (3), `style/*` (5), `ratings/build.py` | 9 | Dataset and research tooling; Stage 2S still changing. Revisit when next edited. |
| Vendored `MelBandRoformer.forward` | 1 | Third-party code stays as upstream wrote it |

**TypeScript app (phase 4, gated on open question 1)**

12 complexity warnings: `main/env.ts` (`bootstrap`, `detectJsRuntime`, `detectTools`, `ensureGpuEngine`), `main/index.ts` (`whenReady` callback), `main/pipeline.ts` `runSeparation`, `main/smoke.ts` `runSmoke`, and the `App`, `Home`, `Player`, `Processing`, `Settings` components.

Recommended: **accept all 12 for now**. M4 rewrites the processing UI and main-process runner (T24-T26), the app has almost no tests, and the code is forked from upstream StemKit, so splitting now adds merge conflicts and work that gets redone. Split what survives M4.

The `src/main` concentration warning (44% of lines): accept. It reflects the Electron layout, not a defect.

Accepted items go in `docs/archify-accepted.md` (file, function, reason, when to revisit).

## 4. Phases

Each phase ends in its own commit on a branch off `t2/build`.

0. **Baseline:** engine tests, ruff, `npm run typecheck`, `npm test` all recorded green.
1. **Icons cycle** and the `SPEC.md` §9 line.
2. **Chart readers.** First add characterization tests that pin current parsed output on fixtures, including drum, fret and vocal tracks. Then split one file at a time. Shared logic between the `.chart` and `.mid` readers is merged only where output is already identical.
3. **Engine core**, same method, one module per commit.
4. **App** (only if question 1 says split).
5. **Re-run Archify**, write `docs/archify-accepted.md`, record counts.

## 5. Verification

- `uv run pytest` and `uv run ruff check` in `engine/` (1439 pass, 3 skip as of 2026-12-06).
- Phases 2-3: run the real pipeline on 3 songs before and after; `analysis.json` must match apart from timestamps and timings. Reuse the separation cache.
- Phases 1 and 4: `npm run typecheck`, `npm test`, then start the app and check each touched screen.
- Done when: Archify shows 0 errors, and every remaining warning appears in `docs/archify-accepted.md`.

## 6. Boundaries

- **Always:** behaviour-preserving changes only; tests before a split; a bug found on the way is reported, not silently fixed.
- **Ask first:** changing any stage version, threshold, schema or cached-output key.
- **Never:** edit vendored code, suppress or reconfigure the analyzer to hide warnings, run alongside an active manager/worker run on this repo, push or merge to `main`.

## 7. Out of scope

Info-level findings (114), app/engine integration (M4), library tool integration, new features.

## 8. Open questions

1. App functions: accept until after M4 (recommended), or split now?
2. Bench and research code: accept (recommended), or split all 41 Python warnings?
3. Timing: now, while the project waits on your R12 ratings (recommended), or after Checkpoint 2?
