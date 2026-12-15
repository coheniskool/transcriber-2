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
- [x] W2 T10d Real-song drum check · T10a T10b T10c · Haiku 5.5 / low · S
- [x] W2 T14 Inputs, failure isolation, runtime · T8 · Sonnet 5.5 / medium · M
- [x] W3 T11 Guitar + bass via STRUM · T10 · Sonnet 5.5 / medium · M
- [x] W3 T13a Tempo reconciliation + disagreement rule · T9 T10 · Opus 5.5 / high · M
- [x] W3 T13b Sections adapter · T10 · Sonnet 5.5 / medium · S (parallel to T13a)
- [x] W3 T13c Wire tempo map + sections, flag test · T13a T13b · Sonnet 5.5 / medium · S
- [x] W3 T13d Real-song tempo check · T13c · Haiku 5.5 / low · S
- [x] W4 T12 Vocals + keys · T11 · Sonnet 5.5 / medium · M
- [x] W5 T15 Tab, MIDI, reference-chart overrides · T12 T4b · Sonnet 5.5 / medium · M

## Stage 2F: Evaluation repair (plan v4, 2026-11-30; detail in `tasks/plan-checkpoint2-followups.md`)
- [x] W1 R1 Input guard + tests · — · Sonnet 5.5 / medium · S
- [x] W1 R2 Audit T11/T12/T13d/T14 inputs · — · Haiku 5.5 / low · S
- [x] W1 R3 Read ChartGenEval, An et al., audio2chart, STRUM eval · — · Sonnet 5.5 / medium · S
- [x] W1 R7 scan-chart licence + wrapper · — · Sonnet 5.5 / medium · S
- [x] W1 R8 STRUM leakage screen · — · Sonnet 5.5 / medium · S
- [x] W1 R16 Tab/MIDI known-answer tests (Slakh) · — · Sonnet 5.5 / medium · S
- [x] W1 R17 Require track choice in multi-track files · — · Sonnet 5.5 / medium · S
- [x] W1 R19 Tempo snapping check per adapter · — · Haiku 5.5 / low · S
- [x] W1 R21a Tempo halve/double override (D5) · — · Sonnet 5.5 / medium · S (tempo amendment)
- [x] W1 R23 STRUM confidence probe (drums, guitar/bass) · — · Sonnet 5.5 / medium · M (v5, A2)
- [x] W1 R24 nightq overnight queue (`~/Projects/nightq`) · — · Sonnet 5.5 / medium · M (v5, A2)
- [x] W1 R26 `t2 chart diff` · — · Sonnet 5.5 / medium · S (v5, A2)
- [x] W2 R4 Evaluation protocol v2 (design) · R3 · Opus 5.5 / high · S
- [x] W2 R16b Aligner fixes: beat-multiple peaks, sparse-part drift, refusal text · R16 · Sonnet 5.5 / medium · S (added 2026-12-01, parallel to R4)
- [x] W3 R16b-verify Re-run the T15 real-song alignment cases + check the 10 ms sparse-drift threshold on ≥3 more sparse stems · R16b · Haiku 5.5 / low run via nightq, Sonnet 5.5 / medium report · S (added 2026-12-01; must pass before R6 or any scored run; does not block R5 build; if it fails, escalate to boss)
- [x] W3 R5 Evaluation v2 implementation + metric mutation tests · R4 R16b · Sonnet 5.5 / medium · M
- [x] W3 R9 Chart-quality gate spec + rubric; one batched request to Aaron · R4 · Opus 5.5 / high · M
- [x] W3 R27 Vocals, keys, sustain readers + metrics · R4 · Sonnet 5.5 / medium · M (v5, A2; parallel to R5)
- [x] W4 R6 Drum repair run + Kings and Queens tempo rerun (SCORED 2026-12-03, report merged: stems arm 0.900 mean F1 on 5 songs vs mix 0.834; controls pass; drift_check_weak list empty. FINDING: song.opus for Foolin' and K\&Q is a lone backing track, not the mix; their mix arms rerun via nightq 1203-f892 (`r6_run.py --mix-fix`), tick R6 when that is scored and R6.md updated) · R1 R5 R16b-verify · Haiku 5.5 / low · S (DONE 2026-12-04: all 7 songs both arms scored; stems 0.897 vs mix 0.838 eval-v2 F1@50; tasks/findings/R6.md)
- [x] W4 R10 Gate metrics design · R9 · Opus 5.5 / high · S
- [x] W4 R12 Rating sheet; Aaron rates ~20 songs · R9 · Sonnet 5.5 / medium · S + Aaron (BUILT 2026-12-05: folder F:	ranscriber-2
atings
12or-aaron, 20 plays; AWAITING Aaron ratings; tasks/findings/R12.md)
- [x] W4 R14 Real-release arm (≥5 songs) · R5 + Aaron's audio · Sonnet 5.5 / medium · S (INPUT PREP DONE 2026-12-05: only 1 of 8 official uploads qualifies (Cancer Bats, offset -7.359 s); AC9 needs 5, NOT MET; no scoring run; Aaron decision: pick charts whose audio is the official release; tasks/findings/R14.md)
- [x] W5 R25 Noise floor (may run on R6 Set 1 as "provisional: Set 1, re-baseline on R13 dev set") (5 repeats via nightq) + regression baseline · R5 R24 dev set · Haiku 5.5 / low run, Sonnet 5.5 / medium report · S (v5, A2; ≈6–10 GPU h) (DONE 2026-12-04, provisional Set 1 baseline: 5 repeats identical for drums/guitar/bass so noise floor = 0; separation noise not measured; tasks/findings/R25.md)
- [x] W4 R18 Real tab/MIDI files (also report the sparse-part drift statistic per file; recalibrate the 10 ms threshold when R18 or R13 adds sparse cases) · R16 R16b R17 + Aaron's files · Sonnet 5.5 / medium · S (DONE 2026-12-05: 2 real MIDIs (Black Dog, Gallows Pole) all parts refused by aligner (tab/recording tempo mismatch), track picking OK; D2 repeat signs UNTESTED GAP; tasks/findings/R18.md)
- [x] W4 R18b-design Tempo-following alignment of user tabs/MIDI (content-only, audio supplies timing; DTW/HMM, no global tempo fit; metrics; refusal rule; merge into detector output) · R18 R21 · Opus 5.5 / high · S (Aaron-approved 2026-12-05 with constraint, see plan.md R18b) (DONE 2026-12-05: tasks/findings/R18b-design.md; spike kappa follow 0.36-0.81 vs global-fit ~0; thresholds dev-tuned; 5 open questions for Aaron)
- [x] W4 R18b-build Implement aligner + merge per R18b-design; synthetic rubato/stretch tests · R18b-design · Sonnet 5.5 / medium · M (PROGRESS 2026-12-05: build-a 9252f1c + build-b a5a3f99 merged, 1371 pass; build-c a748466 merged (1389 pass); build-d + fix-3b dispatched) (build-d b09e3a9 merged; synthetic only)
- [x] W4 R18b-fix Fold in R18 defects: pad-voice keys pick, mandolin counted as guitar, tie-guitar case, Black Dog bass near-threshold refusal · R18b-design · Sonnet 5.5 / medium · S (parallel to R18b-build) (DONE 2026-12-05 fc311d8; synthetic-tested only, real-file check goes to R18b-run; choose_by_audio wiring = fix-3b after build-d)
- [x] W4 R18b-null Null-based refusal rule (K~20 seeded permuted/shifted nulls, accept only if real beats null p95 + margin, report z); must-refuse: lane-permuted, noise, other song; must-accept: rubato synth, library charts vs own stems; xfail -> pass · R18b-build · Sonnet 5.5 / medium · S (boss ruling 2026-12-05; blocks R18b-run) (DONE 2026-12-06 5f70b66: 21 seeded nulls in 3 kinds, margin 0.05 dev-tuned; all refusal controls refused, 2 MIDIs + 2 library charts accepted; Stairway and Viva la Vida own-stem kappa 0.24/0.22 NOT accepted, uninvestigated)
- [x] W4 R14b Redraw real-release list (>=5 qualifying, test-split, outside-STRUM, official uploads; selection bias to R13 limitations) + prepare separated-drums nightq job for old rows 1,2,6 · R14 · Sonnet 5.5 / medium (checks scripted) · S (Aaron "Yes, both" 2026-12-05) (DONE 2026-12-06 41413e6: 19/24 tried rows qualify (>=5 met, provisional until R13 locks, selection bias noted in R14.md); sepdrums job 1206-dd69 queued+running; by-ear: Cancer Bats, Hyperdrive, Redemption)
- [x] W4 R18b-run Run on Black Dog + Gallows Pole and synthetic cases; record sequence/interval/section metrics · R18b-build R18b-fix · Haiku 5.5 / low run, Sonnet 5.5 / medium report · S (DONE 2026-12-06: tasks/findings/R18b-run.md; BD kappa 0.52 / GP 0.575 song mean, null z 22.9 / 22.6; GP tail 227-306 s and BD 11 s gaps reported uncovered; Stairway low kappa = silent lead-in, trimmed 0.24 -> 0.56; one metrics fix; thresholds unchanged)
- [x] W4 R18c Silence-aware start for the follow aligner (trim leading/trailing silence on tab and stem before DTW, map times back; Stairway kappa>=0.5 coverage>=0.7; Black Dog/Gallows Pole verdicts and kappa within 0.02; all R18b-run negatives still refused; synthetic long-silence lead-in) · R18b-run · Sonnet 5.5 / medium · S (boss 2026-12-06; autonomy ends end of Sunday, leave at whatever stage reached) (DONE 2026-12-06 c5225d0: Stairway kappa 0.239->0.590 cov 0.885; MIDI joint runs identical; negatives all refused; Black Dog drum CHART kappa -0.028, GP bass alone now accepted, decoy g2 refused by null only; trim settings tuned on Stairway only)
- [x] W5 R11 Gate implementation + mutation tests · R10 R7 R8 · Sonnet 5.5 / medium · M
- [x] W5 R20 Tempo design (D1/D3, D4 conditional, D6 design + measurement, drum re-snap) · R19 R6 · Opus 5.5 / high · M (DONE 2026-12-03, tasks/findings/R20.md; R21b-R21h rows proposed in §7, awaiting boss ruling before added)
- [x] W6 R13 Calibrate gate, freeze dev + locked sets · R11 R12 · Opus 5.5 / high · S (DONE 2026-12-10, tasks/findings/R13.md: gate-v2 (kick-stem fix), no threshold moved; held-back half B passes SPEC 6.6 (damaged 1/1 rejected, 1 of 8 trusted rejected), weak evidence; 14 manifests frozen in F:\transcriber-2\sets\r13; R04/R18/R02 await Aaron; STRUM-on-rejects nightq 1210-4396/1210-a91e pending)
- [x] W6 R21 Tempo implementation (+D6 reference tempo, D4 if R20 says) · R20 R21a · Sonnet 5.5 / medium · M (parent: done when R21b-R21h are done) (b-h merged 2026-12-04; D1 fit and D3 results weak on dev, see R21h)
- [x] W6 R21b D1 beat map + D4a level/fold + `tempo_level` flag + `reconcile.check_map` + `detect.tempo` method setting (default strum, stage v2) · R20 R21a · Sonnet 5.5 / medium · M (DONE 2026-12-04, merged)
- [x] W6 R21c D3 section refit (`t2.tempo.refit`, drum-stem onset envelope) · R20 (parallel to R21b) · Sonnet 5.5 / medium · S (DONE 2026-12-04, merged)
- [x] W6 R21d D6 `--reference-tempo` + `t2 tempo-reference` + `TempoMap.origin_s` (schema version bump; done-when: JSON Schema re-exported and a test that a map with no `origin_s` still loads) · R20 R21a (parallel) · Sonnet 5.5 / medium · M (DONE 2026-12-04, merged)
- [x] W6 R21e Drum onsets persisted (`detect.drums` v5: `time` = V14 onset, `strum_time` kept, rule-added share in stats) · R20 R23 (parallel) · Sonnet 5.5 / medium · S (DONE 2026-12-04, merged)
- [x] W6 R21f `t2 bench tempo` (port measure_existing.py metrics + §3.5 drum grid fit; reproduce r20-measure.json to 3 dp) · R20 (parallel) · Sonnet 5.5 / medium · M (DONE 2026-12-04, merged)
- [x] W6 R21g GPU backfill: detect.drums v5 on the 10 dev songs (all arms) + STRUM-drums BPM A/B on Blink, Kings and Queens, Garbage, 3 Doors Down · R21e R24 · Haiku 5.5 / low (nightq, ≈20 runs × ≤50 s; queue after the R6 mix-fix and R25 repeats) · S (DONE 2026-12-04: backfill 17 arms + A/B 7 arms run; F:	ranscriber-2\out
21g
21g-summary.md; analysed in R21h)
- [x] W6 R21h Dev tempo run: `t2 bench tempo` all methods on dev songs; tune the §4 dev thresholds (dev-tuned only; re-confirm on R13 locked set before R22, report a miss as a finding, no re-tune); findings table · R21b R21c R21d R21f R21g · Haiku 5.5 / low run, Sonnet 5.5 / medium tuning note · S (DONE 2026-12-04, tasks/findings/R21h.md: dev-tuned, re-confirm on R13 locked set; D1 hit35 0.909 vs raw beat-this 0.956, D3 fails on dev)
- [x] W6 R21i D1 fit fix on dev songs (plausibility clamp, raw-beat-this+D4a baseline arm; D3 not adopted) · R21h · Sonnet 5.5 / medium · S (boss 2026-12-04; see plan.md R21) (DONE 2026-12-04: drop D1 fit; baseline + plausibility rule; 0 octave s, 0 implausible tempi, hit35 0.947 vs raw 0.956 within MDE; tasks/findings/R21i.md)
- [x] W6 R21j Diagnose worst10 drop (0.526 vs raw beat-this 0.696) on the R21i baseline: fold parity / phase / tracker miss; fix with failing test first if a bug · R21i · Sonnet 5.5 / medium · S (boss 2026-12-04; dev-only, defaults unchanged) (DONE 2026-12-04: fold_beats parity bug fixed, worst10 0.526->0.725 vs raw 0.696; tasks/findings/R21j.md)
- [x] W6 R20t (done 2026-12-10, all 21 songs; likely double-time, see `ratings\r20t\tapping-note.md`) Aaron taps quarter-note level (+ per-section changes) for dev and R13 tempo songs · R13 · Aaron ≈2 min/song · S
- [x] W7 R15 Headline drums/guitar/bass run, both arms · R13 R14 R6 · Haiku 5.5 / low run, Sonnet 5.5 / medium report · S
- [x] W7 R22 Tempo run + ADR-010 · R21 R13 · Haiku 5.5 / low run, Opus 5.5 / high decision · S
- [x] W8 R28s Score sections per method from the existing R22 bench and dev runs (CPU only, no reruns, no tuning); report whether any method wins by section · R22 · Sonnet 5.5 / medium · S (Aaron, CP2 2026-12-11: score first, build nothing yet)
- [ ] W8 R28a Section-wise tempo arbitration design (D7) — only if R28s shows section winners and Aaron agrees · R28s · Opus 5.5 / high · S · on hold (ADR-010)
- [ ] W8 R28b Section-wise tempo arbitration build + locked test — only after R28a · R28a · Sonnet 5.5 / medium · M · on hold (ADR-010)
- [x] W8 R29 Wire `baseline_clamp` as `detect.tempo` default, one tempo event per clamped beat (stage version bump); test that rendering the map back to beats keeps hit35 within 0.01 of `baseline_clamp` on the dev tempo set · ADR-010 · Sonnet 5.5 / medium · M (Aaron accepted ADR-010 at CP2 2026-12-11)
- [x] W8 R30 Tempo level: target the chart's convention; octave-ambiguity review flag; persisted per-song level override (D5, on R21a's `t2.tempo.scale`); manual override for Underoath "In Division" (x0.5) · R29 R21a · Sonnet 5.5 / medium · S (Aaron, CP2 2026-12-11)
- [x] W8 R31 Guitar and bass lane models: research task to improve lane assignment (R15: lane accuracy 0.17-0.43, near chance); design first, GPU runs through nightq · R15 · Opus 5.5 / high design, Sonnet 5.5 / medium build · L (Aaron, CP2 2026-12-11) (design + Stage 0 code merged 2026-12-12; Stage 0 run queued in nightq; stages 1-2 not approved) (Stage 0 run 2026-12-14: guitar and bass both STOP; stages 1-2 not approved)
- [x] W8 R32 Guitar and bass sit 15-19 ms late against the drum-derived offset (R15 section 1): find the cause (detector latency, onset definition, chart convention) and report; fix only if the cause is clear · R15 · Sonnet 5.5 / medium · S (Aaron, CP2 2026-12-11) (cause found; 8 ms adapter merged 2026-12-12, approved by Aaron; locked rerun queued in nightq) (DONE 2026-12-14, locked rerun cp2-r15-charts-locked-2 logged; F:\transcriber-2\out\r15b\report)
- [x] W8 R33 Gate revision (gate-v3), applied 2026-12-11 on Aaron's go; see tasks/findings/R33.md; frozen sets not regenerated. Original proposal text: (gate-v3): `phantom.run_s.drums` 12 -> 18 s, from Aaron's statement that R04 Look Left "Top" is trusted (R13 section 11a; no measured play). Not applied: it needs a new revision, a re-run of the mutation suite and the rated gate, and a report of which frozen-set rows change. Aaron approves before anything moves · R13 · Sonnet 5.5 / medium · S (proposed 2026-12-11)
- [x] **CHECKPOINT 2:** signed off by Aaron 2026-12-11 (4 songs incl. Dead Wrong, R13 statements, R33 applied). Original text: Aaron reviews `analysis.json` for 3 songs, ADR-009, R15, R22 (ADR-010) and R13 (R15 and ADR-010 decided 2026-12-11; analysis.json for 3 songs and R13 still open)

## Stage 2.5: Chart style analysis (S1–S3 may run alongside Stage 2)
v4: S4–S7 use only gate-passed charts (R13) and R5's metrics; see the A1 notes in `plan.md`.
- [x] W1 S1 Tiers + gold set · T4b · Sonnet 5.5 / medium · S
- [x] W2 S2a Encoding map + instrument-note decoder · S1 T8 · Opus 5.5 / high · M
- [x] W2 S2c `.mid` meta, vocals, sections · T8 · Sonnet 5.5 / medium · M (parallel to S2a)
- [x] W2 S2b `.chart` reader · S2a · Sonnet 5.5 / medium · M
- [x] W2 S2d Cross-check 20 Tier 1 songs · S2b S2c · Sonnet 5.5 / medium · S
- [x] W3 S3 Feature extraction · S2 · Sonnet 5.5 / medium · L
- [x] W4 S4a Rule schema + published-rule catalogue (read the docs) · S3 CP2 · Opus 5.5 / xhigh · M (DONE 2026-12-11, merged 2adad32)
- [x] W4 S4b Mining engine · S4a · Sonnet 5.5 / medium · M (code merged 2026-12-12; full gate + mining queued in nightq, not yet run) (DONE 2026-12-14, full gate + mining run)
- [x] W4 S4c Priors + charter profiles · S4a · Sonnet 5.5 / medium · M (parallel to S4b) (code merged 2026-12-12; full run queued in nightq, not yet run) (DONE 2026-12-14, priors and profiles built)
- [x] W4 S4d Conflicts + rule review · S4b · Opus 5.5 / xhigh · M (DONE 2026-12-14, docs/chart-style-conflicts.md, C01-C13 await Aaron)
- [x] W4 S5 Human agreement ceiling · S3 CP2 · Sonnet 5.5 / medium · M (DONE 2026-12-11, merged 0475f92; AC-S9 met for bass only, guitar and keys blocked, accepted by Aaron)
- [x] W4 S7a Reducer design · S3 CP2 · Opus 5.5 / high · M (DONE 2026-12-11, merged 2e93698; -0.10 non-inferiority margin approved by Aaron)
- [x] W4 S7b Reduction dataset · S2 S1 · Sonnet 5.5 / medium · M (parallel to S7a)
- [x] W4 S7c Baseline reducers + agreement metric · S2 · Sonnet 5.5 / medium · M (parallel to S7a)
- [x] W4 S7d Fit, compare, verdict (AC-S10) · S7a S7b S7c · Sonnet 5.5 / medium · M (code merged 2026-12-12; train/dev queued in nightq; locked verdict not run) (DONE 2026-12-14, locked verdict: learned for bass Hard/Easy and keys Easy; tasks/findings/S7d.md)
- [x] W5 S6a Held-out compliance + false positives · S4 · Sonnet 5.5 / medium · S (code merged 2026-12-12; job 1212-cdca queued after mining) (DONE 2026-12-14, 31 test songs, noisy)
- [x] W5 S6b Mutation specs + style distance · S4 · Opus 5.5 / high · S (parallel to S6a) (DONE 2026-12-12, merged; tasks/findings/S6b.md)
- [x] W5 S6c Mutation harness + priors effect · S6b S5 · Sonnet 5.5 / medium · M (DONE 2026-12-14, AC-S6 FAIL: f1_holds and diversity_priors fail; tasks/findings/S6c.md)
- [x] W5 S6d Full validation run · S6a S6c · Haiku 5.5 / low · S (DONE 2026-12-14, AC-S6 FAIL, see tasks/findings/S6d.md)
- [x] W6 S8 Style guide + conflicts report · S5 S6 S7 · Sonnet 5.5 / medium · M (DONE 2026-12-14, docs/chart-style-guide.md; AC-S6 FAIL, see findings/S6d.md; Moonscraper spot check is Aaron's)
- [x] **CHECKPOINT 2.5:** Aaron reviews style guide, decides conflicts (answered by Aaron 2026-12-14; Moonscraper spot checks still his)

## Stage 3: Outputs (M3)
- [x] W1 T16 Piano output · CP2 · Sonnet 5.5 / medium · M (DONE 2026-12-13, merged; `t2 piano`; readability not reviewed by a person)
- [x] W1 T17a Guitar mapping + builder interface · CP2.5 · Opus 5.5 / high · M (DONE 2026-12-14, merged; ADR-011; follow-up: sustain choice is loose, 8th-spaced notes get 3/8 tails)
- [x] W1 T17b `notes.mid` serialiser · S2 T8 (CP2.5 as written) · Sonnet 5.5 / medium · M (parallel to T17a) (DONE 2026-12-13, merged; round trip 20/20 Tier 1 charts)
- [x] W1 T17c `song.ini` + stem export · T8 (CP2.5 as written) · Sonnet 5.5 / medium · S (parallel to T17a) (DONE 2026-12-13, merged; `t2 export`; not loaded in Clone Hero; decide before CP3: keys stem contains the guitar)
- [x] W1 T17d Bass, drums, keys, vocals builders · T17a T17b · Sonnet 5.5 / medium · M (DONE 2026-12-14, merged; lead vocals only, no harm1)
- [ ] W1 T17f Gameplay stage: sections, star power, drum fills (replaces STRUM's), BRE off, CHOpt + scan-chart · T17d S4 · Sonnet 5.5 / medium · M (v4, rewritten v5) (code merged 2026-12-14; CHOpt half of AC13 not checked: not installed, needs Aaron's OK to download)
- [x] W1 T17e Real-song folder check · T17b T17c T17d T17f · Haiku 5.5 / low · S (Aaron's in-game check at CP3) (DONE 2026-12-14, F:\transcriber-2\out\t17e; in-game check is Aaron's at CP3)
- [x] W2 T18a Review-flag design (AC16) · T17 S7 R23 · Opus 5.5 / high · S (v5, A2) (DONE 2026-12-14, tasks/findings/T18a.md)
- [x] W2 T18b Difficulties + review flags + calibration report · T18a · Sonnet 5.5 / medium · M (DONE 2026-12-14, tasks/findings/T18b.md, model_v1.json committed. AC16 dev leave-one-song-out: drums on, lift 1.85 [1.55, 2.31]; guitar experimental 1.34; bass experimental 1.13. Guitar and bass base error 0.73 and 0.89 cap the possible lift at 1.37 and 1.12, so 1.5 cannot be reached there)
- [x] W2 T20a Bench protocol · S5 T4b · Opus 5.5 / high · S (DONE 2026-12-14, tasks/findings/T20a.md)
- [x] W2 T20b `t2 bench charts` implementation · T17 T20a · Sonnet 5.5 / medium · M (DONE 2026-12-14, merged; 10-song dev rehearsal queued)
- [ ] W2 T20c Full bench run (≥10 songs per instrument) · T20b · Haiku 5.5 / low · S
- [x] W3 T19 Chart lint (+ scan-chart) · T18 S6 R7 · Sonnet 5.5 / medium · S (DONE 2026-12-14, merged; `t2 lint`, hooked into `export --chart`; follow-up: scan.py still rates keys-Easy forbidden notes as error despite C10)
- [ ] W3 T20e Draft usefulness trial (AC15, matched pairs: drums + guitar) · T18 R26 · Sonnet 5.5 / medium · S + Aaron ≈2–4 h (v4, redesigned v5)
- [ ] W4 T20d Blind paired playtest (AC14) · T18 T19 · Sonnet 5.5 / medium · S + Aaron (v4)
- [x] W5 T21 Handoff + M3 report · T16 T19 T20 · Sonnet 5.5 / medium · S (DONE 2026-12-14: F:\\transcriber-2\\drafts, docs/reports/m3-outputs.md, tasks/cp3-packet.md)
- [ ] **CHECKPOINT 3:** Aaron playtests 3 songs, reviews T20d/T20e, decides on STRUM's lane model

## Stage 4: Desktop app (M4)
- [ ] W1 T22 Rebrand, telemetry + updater off (also ship a NOTICE file quoting STRUM\'s MIT declaration; vendored STRUM has no LICENSE file) · CP3 · Haiku 5.5 / low · S
- [ ] W2 T23 Python 3.12 bootstrap + model setup · T22 · Sonnet 5.5 / medium · M
- [ ] W3 T24a Engine contract + job lifecycle (also covers downloader `plan`/`question`/version, SPEC-suite §2) · T23 · Opus 5.5 / high · M
- [ ] W3 T24b Main-process runner · T24a · Sonnet 5.5 / medium · M
- [ ] W3 T24c Processing UI + library view · T24a · Sonnet 5.5 / medium · M (parallel to T24b)
- [ ] W3 T24d Real-run check (YouTube link) · T24b T24c · Haiku 5.5 / low · S
- [ ] W4 T25 Song view timelines · T24 · Sonnet 5.5 / medium · L
- [ ] W4 T26 Export buttons + settings · T24 · Sonnet 5.5 / medium · M
- [ ] W4 T27 Batch queue · T24 · Sonnet 5.5 / medium · M
- [ ] W5 T28 Fresh-install test · T25 T26 T27 · Sonnet 5.5 / medium · S
- [ ] **CHECKPOINT 4:** Aaron installs and uses it


## Stage 5: Suite (SPEC-suite.md)
- [ ] U1 Downloader job skeleton with read-only `report` · T24a CP4 · Sonnet 5.5 / medium · M
- [ ] U2a Record moves and new folders in backups · U1 · Opus 5.5 / high · M
- [ ] U2b Undo moves and new folders · U2a · Sonnet 5.5 / medium · M
- [ ] U3 `file-song`: draft into library · U2b · Sonnet 5.5 / medium · M
- [ ] U4 `add-video` for chosen folders · U3 · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 5a:** Aaron reviews the downloader's filing and video results on the test library.
- [ ] U5 Compare the two offset implementations · CP4 · Opus 5.5 / high · S
- [ ] U6 App runs downloader jobs, with settings · T24b U1 · Sonnet 5.5 / medium · M
- [ ] U7 Finish button and question review list · U3 U4 U6 · Sonnet 5.5 / medium · M
- [ ] U8 End-to-end check (S1) · U7 · Haiku 5.5 / low · S
- [ ] **CHECKPOINT 5b:** Aaron decides whether the app may write to `M:\_Organized\Songs`.
- [ ] U9 `resync` and `screen` actions · U8 · Sonnet 5.5 / medium · S
- [ ] U10 `fix-names` with preview and undo · U9 · Sonnet 5.5 / medium · M
- [ ] U11 `metadata` with preview and undo · U10 · Sonnet 5.5 / medium · S
- [ ] U12 `duplicates` (report only) with preview and undo · U11 · Sonnet 5.5 / medium · M
- [ ] U13 Unplayable-video cleanup with preview and undo · U12 · Sonnet 5.5 / medium · S
- [ ] U14 App library screens and undo · U13 · Sonnet 5.5 / medium · M
- [ ] **CHECKPOINT 5c:** Aaron runs each library action once.
- [x] H1 Downloader honours the hygiene hand-set mark; duplicates report-only (downloader branch `fix/suite-hand-set-and-dedupe`, `7520e1a`, not merged) · done 2026-12-13
- [ ] H2 Compare the overlapping pairs and list what to port (SPEC-suite §8) · U5 · Sonnet 5.5 / medium · S
- [ ] H3 `static-art` and `tidy-review-folders` with preview and undo · U13 H2 · Sonnet 5.5 / medium · M
- [ ] H4 `dump-video` and the app review screen · U14 · Sonnet 5.5 / medium · M
- [ ] H5 `catalog` and `songbook` · H4 · Sonnet 5.5 / medium · M
- [ ] H6 Retire the hygiene window · H3 H4 H5 · Haiku 5.5 / low · S
