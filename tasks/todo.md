# Transcriber 2.0: Todo

Details for each task are in `tasks/plan.md`. Branch `t2/build`, local commits only, one per task.
Format: task · needs · model / effort · size. Tasks in the same wave can run in parallel.
Lettered rows are sub-tasks of one task (split 2026-11-11, `~/.claude/rules/opus-task-splitting.md`): a later row that names the parent (T10, T13, S2, S4, S6, S7, T17, T20, T24) waits for every sub-task. Order within each task is in `tasks/plan.md`.

## Stage 0: Setup
- [x] T0 Branch, existing-work check, commit specs · — · Haiku 5.5 / low · S

## Stage 1: Do stems help? (M1)
- [x] W1 T1 Engine skeleton + `t2 doctor` · T0 · Sonnet 5.5 / medium · S
- [x] W2 T2 Vendor STRUM + `t2 models fetch` · T1 · Opus 5.5 / high · M
- [x] W2 T3 Separation stage + model registry · T1 · Sonnet 5.5 / medium · M
- [x] W2 T4 Reference sets: Slakh + Tier C · T1 · Sonnet 5.5 / medium · M
- [x] W2 T4b Index local CH library · T1 · Sonnet 5.5 / medium · M (audio-match check complete 4,390/4,390; splits refrozen)
- [x] W3 T5 `t2 bench separation` · T3 T4 T4b · Opus 5.5 / high · M
- [x] W4 T6 `t2 bench piano-stem` · T5 · Opus 5.5 / high · M
- [x] W5 T7 M1 report + ADR-007 · T2 T5 T6 · Opus 5.5 / high · S
- [x] W5 T7b Real-piano stems test (SPEC-piano-testset.md) · CP1 · Opus 5.5 / high · M (stems help; see tasks/findings/T7b.md)
- [x] **CHECKPOINT 1:** Aaron reviews M1 report

## Stage 2: Shared engine (M2)
- [x] W1 T8a Schema v1 + shared event model · CP1 · Opus 5.5 / xhigh · M
- [x] W1 T8c Stage runner + cache keys · CP1 · Sonnet 5.5 / medium · S (parallel to T8a)
- [x] W1 T8b JSON Schema, validator, fixture · T8a · Sonnet 5.5 / medium · S
- [x] W1 T8d `t2 run` wiring · T8a T8c · Sonnet 5.5 / medium · S
- [x] W1 T8e Real-song check + AC6 timing · T8b T8d · Haiku 5.5 / low · S
(T8 in later rows means T8a–T8e all done)
- [x] W2 T9 Song-level detectors + chord ADR · T8 · Sonnet 5.5 / medium · M
- [x] W2 T10a STRUM drum adapter + mapping · T8 T2 · Opus 5.5 / high · M
- [x] W2 T10b Drum stage wiring · T8 · Sonnet 5.5 / medium · S (parallel to T10a)
- [x] W2 T10c Onset-F1 module + drum score vs T4b charts · T8 T4b · Sonnet 5.5 / medium · S (parallel to T10a)
- [ ] W2 T10d Real-song drum check · T10a T10b T10c · Haiku 5.5 / low · S
- [x] W2 T14 Inputs, failure isolation, runtime · T8 · Sonnet 5.5 / medium · M
- [x] W3 T11 Guitar + bass via STRUM · T10 · Sonnet 5.5 / medium · M
- [x] W3 T13a Tempo reconciliation + disagreement rule · T9 T10 · Opus 5.5 / high · M
- [x] W3 T13b Sections adapter · T10 · Sonnet 5.5 / medium · S (parallel to T13a)
- [ ] W3 T13c Wire tempo map + sections, flag test · T13a T13b · Sonnet 5.5 / medium · S
- [ ] W3 T13d Real-song tempo check · T13c · Haiku 5.5 / low · S
- [ ] W4 T12 Vocals + keys · T11 · Sonnet 5.5 / medium · M
- [ ] W5 T15 Tab, MIDI, reference-chart overrides · T12 T4b · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 2:** Aaron reviews `analysis.json` for 3 songs

## Stage 2.5: Chart style analysis (S1–S3 may run alongside Stage 2)
- [ ] W1 S1 Tiers + gold set · T4b · Sonnet 5.5 / medium · S
- [ ] W2 S2a Encoding map + instrument-note decoder · S1 T8 · Opus 5.5 / high · M
- [ ] W2 S2c `.mid` meta, vocals, sections · T8 · Sonnet 5.5 / medium · M (parallel to S2a)
- [ ] W2 S2b `.chart` reader · S2a · Sonnet 5.5 / medium · M
- [ ] W2 S2d Cross-check 20 Tier 1 songs · S2b S2c · Sonnet 5.5 / medium · S
- [ ] W3 S3 Feature extraction · S2 · Sonnet 5.5 / medium · L
- [ ] W4 S4a Rule schema + published-rule catalogue (read the docs) · S3 CP2 · Opus 5.5 / xhigh · M
- [ ] W4 S4b Mining engine · S4a · Sonnet 5.5 / medium · M
- [ ] W4 S4c Priors + charter profiles · S4a · Sonnet 5.5 / medium · M (parallel to S4b)
- [ ] W4 S4d Conflicts + rule review · S4b · Opus 5.5 / xhigh · M
- [ ] W4 S5 Human agreement ceiling · S3 CP2 · Sonnet 5.5 / medium · M
- [ ] W4 S7a Reducer design · S3 CP2 · Opus 5.5 / high · M
- [ ] W4 S7b Reduction dataset · S2 S1 · Sonnet 5.5 / medium · M (parallel to S7a)
- [ ] W4 S7c Baseline reducers + agreement metric · S2 · Sonnet 5.5 / medium · M (parallel to S7a)
- [ ] W4 S7d Fit, compare, verdict (AC-S10) · S7a S7b S7c · Sonnet 5.5 / medium · M
- [ ] W5 S6a Held-out compliance + false positives · S4 · Sonnet 5.5 / medium · S
- [ ] W5 S6b Mutation specs + style distance · S4 · Opus 5.5 / high · S (parallel to S6a)
- [ ] W5 S6c Mutation harness + priors effect · S6b S5 · Sonnet 5.5 / medium · M
- [ ] W5 S6d Full validation run · S6a S6c · Haiku 5.5 / low · S
- [ ] W6 S8 Style guide + conflicts report · S5 S6 S7 · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 2.5:** Aaron reviews style guide, decides conflicts

## Stage 3: Outputs (M3)
- [ ] W1 T16 Piano output · CP2 · Sonnet 5.5 / medium · M
- [ ] W1 T17a Guitar mapping + builder interface · CP2.5 · Opus 5.5 / high · M
- [ ] W1 T17b `notes.mid` serialiser · S2 T8 (CP2.5 as written) · Sonnet 5.5 / medium · M (parallel to T17a)
- [ ] W1 T17c `song.ini` + stem export · T8 (CP2.5 as written) · Sonnet 5.5 / medium · S (parallel to T17a)
- [ ] W1 T17d Bass, drums, keys, vocals builders · T17a T17b · Sonnet 5.5 / medium · M
- [ ] W1 T17e Real-song folder check · T17b T17c T17d · Haiku 5.5 / low · S (Aaron's in-game check at CP3)
- [ ] W2 T18 Difficulties + review flags · T17 S7 · Sonnet 5.5 / medium · M
- [ ] W2 T20a Bench protocol · S5 T4b · Opus 5.5 / high · S
- [ ] W2 T20b `t2 bench charts` implementation · T17 T20a · Sonnet 5.5 / medium · M
- [ ] W2 T20c Full bench run (≥10 songs per instrument) · T20b · Haiku 5.5 / low · S
- [ ] W3 T19 Chart lint · T18 S6 · Sonnet 5.5 / medium · S
- [ ] W4 T21 Handoff + M3 report · T16 T19 T20 · Sonnet 5.5 / medium · S
- [ ] **CHECKPOINT 3:** Aaron playtests 3 songs

## Stage 4: Desktop app (M4)
- [ ] W1 T22 Rebrand, telemetry + updater off · CP3 · Haiku 5.5 / low · S
- [ ] W2 T23 Python 3.12 bootstrap + model setup · T22 · Sonnet 5.5 / medium · M
- [ ] W3 T24a Engine contract + job lifecycle · T23 · Opus 5.5 / high · M
- [ ] W3 T24b Main-process runner · T24a · Sonnet 5.5 / medium · M
- [ ] W3 T24c Processing UI + library view · T24a · Sonnet 5.5 / medium · M (parallel to T24b)
- [ ] W3 T24d Real-run check (YouTube link) · T24b T24c · Haiku 5.5 / low · S
- [ ] W4 T25 Song view timelines · T24 · Sonnet 5.5 / medium · L
- [ ] W4 T26 Export buttons + settings · T24 · Sonnet 5.5 / medium · M
- [ ] W4 T27 Batch queue · T24 · Sonnet 5.5 / medium · M
- [ ] W5 T28 Fresh-install test · T25 T26 T27 · Sonnet 5.5 / medium · S
- [ ] **CHECKPOINT 4:** Aaron installs and uses it
