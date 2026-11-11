# Transcriber 2.0: Todo

Details for each task are in `tasks/plan.md`. Branch `t2/build`, local commits only, one per task.
Format: task · needs · model / effort · size. Tasks in the same wave can run in parallel.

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
- [ ] W2 T9 Song-level detectors + chord ADR · T8 · Sonnet 5.5 / medium · M
- [ ] W2 T10 Drums via STRUM · T8 T2 · Opus 5.5 / high · M
- [ ] W2 T14 Inputs, failure isolation, runtime · T8 · Sonnet 5.5 / medium · M
- [ ] W3 T11 Guitar + bass via STRUM · T10 · Sonnet 5.5 / medium · M
- [ ] W3 T13 Tempo map + sections · T9 T10 · Opus 5.5 / high · M
- [ ] W4 T12 Vocals + keys · T11 · Sonnet 5.5 / medium · M
- [ ] W5 T15 Tab, MIDI, reference-chart overrides · T12 T4b · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 2:** Aaron reviews `analysis.json` for 3 songs

## Stage 2.5: Chart style analysis (S1–S3 may run alongside Stage 2)
- [ ] W1 S1 Tiers + gold set · T4b · Sonnet 5.5 / medium · S
- [ ] W2 S2 Chart parser to shared event model · S1 T8 · Opus 5.5 / high · L
- [ ] W3 S3 Feature extraction · S2 · Sonnet 5.5 / medium · L
- [ ] W4 S4 Mine rules, priors, profiles (read published docs) · S3 CP2 · Opus 5.5 / xhigh · L
- [ ] W4 S5 Human agreement ceiling · S3 CP2 · Sonnet 5.5 / medium · M
- [ ] W4 S7 Learned difficulty reducer · S3 CP2 · Opus 5.5 / high · L
- [ ] W5 S6 Validate rules + priors · S4 · Opus 5.5 / high · M
- [ ] W6 S8 Style guide + conflicts report · S5 S6 S7 · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 2.5:** Aaron reviews style guide, decides conflicts

## Stage 3: Outputs (M3)
- [ ] W1 T16 Piano output · CP2 · Sonnet 5.5 / medium · M
- [ ] W1 T17 CH chart writer, Expert · CP2.5 · Opus 5.5 / high · L
- [ ] W2 T18 Difficulties + review flags · T17 S7 · Sonnet 5.5 / medium · M
- [ ] W2 T20 `t2 bench charts` · T17 T4b S5 · Opus 5.5 / high · M
- [ ] W3 T19 Chart lint · T18 S6 · Sonnet 5.5 / medium · S
- [ ] W4 T21 Handoff + M3 report · T16 T19 T20 · Sonnet 5.5 / medium · S
- [ ] **CHECKPOINT 3:** Aaron playtests 3 songs

## Stage 4: Desktop app (M4)
- [ ] W1 T22 Rebrand, telemetry + updater off · CP3 · Haiku 5.5 / low · S
- [ ] W2 T23 Python 3.12 bootstrap + model setup · T22 · Sonnet 5.5 / medium · M
- [ ] W3 T24 App runs the engine · T23 · Opus 5.5 / high · L
- [ ] W4 T25 Song view timelines · T24 · Sonnet 5.5 / medium · L
- [ ] W4 T26 Export buttons + settings · T24 · Sonnet 5.5 / medium · M
- [ ] W4 T27 Batch queue · T24 · Sonnet 5.5 / medium · M
- [ ] W5 T28 Fresh-install test · T25 T26 T27 · Sonnet 5.5 / medium · S
- [ ] **CHECKPOINT 4:** Aaron installs and uses it
