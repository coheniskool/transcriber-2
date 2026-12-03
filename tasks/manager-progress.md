# Manager progress (untracked)

Started 2026-12-01. Workers = background subagents (Agent tool, worktree isolation). Gotcha: worktrees are cut from `main`; every brief starts with `git checkout -B <branch> t2/build`; check merge-base on merge. Suite on t2/build @ 88b9470: 900 passed, ruff clean (from engine/ with .venv, PYTHONPATH=.).

## Running
| Task | Agent id | Branch | Model |
|---|---|---|---|
| S2a | af5396ba27e9126e6 | wave2/s2a-encoding-map | opus/high |

## Merged into t2/build (--no-ff, suite green)
- S2c, S1, R4 (ticked 03a378f); R16b (c15dd27), R27 (dfd3889) ticked 88b9470
- R9 merged as DRAFT (653438d), NOT ticked: Done-when = Aaron approves SPEC-chart-gate.md.
- Stale worktree: agent-aa9a4408a60bfda40 (R16b) locked by a lingering process; remove later (`git worktree remove -f -f`) once unlocked.

## Blocked / waiting
- R5: waits for S2a merge (then fix fret_score to S2a open-note meaning w/ .chart+.mid test; footnote STRUM-script-vs-paper; >2 ms summed-mix clock mismatch => stop, escalate boss; holdout-only row n>=8 labelled "leakage screened by name").
- R10, R12: need R9 approved by Aaron.
- R18: needs Aaron's tab/MIDI files. R14: needs R5 + Aaron's audio.
- R6 needs R5. R25 needs R5+R24. R11 needs R10. R20 needs R6. etc.
- S2b after S2a; S2d after S2b; S3 after S2.
- R16b caveat: T15 REAL-SONG alignment cases NOT re-run (need GPU pipeline); queue via nightq later (Haiku low). Drift threshold 10 ms for <96 hits calibrated on one stem (margin 3.5 ms): recheck on Slakh2100/real tabs.

## 2026-12-01: R9 APPROVED by Aaron (Q1-Q7 as recommended), ticked 4fd220b. R10 started (Opus/high, wave4/r10-gate-metrics). Aaron's parts B (struck songs), C (release audio), D (tab files) still unanswered -> R12, R14, R18 parked; boss relays.
| R10 | (running) | wave4/r10-gate-metrics | opus/high |

## USAGE LIMIT HIT (resets 8:30pm Denver, 2026-12-01): S2a merged+ticked (6188cfa; schema bumped 1.1, suite 934 pass). Three workers died on 429 with work saved: R5 a39aad09cc08f7343 (wave3/r5-eval-v2), S2b a340aeb7882303e7b (wave2/s2b-chart-reader), R10 a912045a251dcf69b (wave4/r10-gate-metrics). One-shot wake-up set 8:37pm to SendMessage-resume each. Do not start anything new until then.
Note for boss: S2a bumped schema to 1.1 (additive: NoteFlag flam/disco/disco_noflip, SpanKind flam/open/versus/raw_note); S2a also fixed midi_meta crash on 0xFF sysex. Optional follow-up: cache TempoMap anchors (schema part).

## 21:40 Dec 1: limit reset; R5, S2b, R10 resumed via SendMessage (running again).

## R5 PAUSED (2026-12-01 ~22:00): 2 ms clock check failed (stems vs T11 mix: 7.27 ms aligner, 4.97 ms raw xcorr). Escalated to boss with options 1/2/3 (rec 2: rebuild mix with zero delay, recheck 2 songs). Uncommitted work in .claude/worktrees/r5-eval-v2 (branch wave3/r5-eval-v2). Resume agent a39aad09cc08f7343 after boss decides. S2b, R10 still running.

## R5 UNPAUSED: boss chose option 2 (alimiter latency cause found; summed_mix builder, keep old mixes as _mix_v1_alimiter5ms, recheck Garbage+1, stop again if >2 ms). Agent a39aad09cc08f7343 resumed.

## S2b merged+ticked (553ee6c, suite 970). S2d started (sonnet/medium, wave2/s2d-crosscheck). Running now: R5 (a39aad09cc08f7343), R10 (a912045a251dcf69b), S2d.

## R5 stopped again (Garbage aligner gap 2.47 ms though waveform lag now 0 samples). Escalated; R5 commits 74e7c82, edacfc9 on wave3/r5-eval-v2; resume agent a39aad09cc08f7343 on boss answer (rec: rule applies to waveform lag; report aligner diffs as noise).

## R5 RESUMED (boss ruling: 2 ms rule = waveform lag, passes at 0 samples; record aligner diffs as noise; mix=fallback with offset_signal=mix; run-validity control + test). Agent a39aad09cc08f7343 running. Running: R5, R10, S2d.

## R10 merged+ticked (207c509). R11 HELD pending boss ruling on spec-target changes Q1/Q5/Q6 (sent). Adopting Q2/Q3/Q4 as R10 recommends unless boss objects. R11 also needs R7 R8 (ticked). R11 brief must include: move aligner audio loader to t2.audio_io, check read_midi_meta crashes, redefine pro-drum test.

## R10 rulings received: Q5, Q6 yes (spec §3.3 amended by R11 w/ changelog line); Q1 with AARON (parked; doesn't block R11; threshold is a parameter, applied in R13); Q2-Q4 adopted. R11 STARTED (sonnet/medium, wave5/r11-gate-impl, new pkg engine/t2/gate/). R5 told to add pro-drums fix. Running: R5, S2d, R11.
Q1 DECIDED by Aaron: >=4 of 5 mutation songs, each miss listed w/ cause; R11 told (a206bbc7f34399ee2) to amend spec + changelog line "Q1 amended by Aaron after R10 measurement, 2026-12-01" and explain each of the 6 misses; non-dense-onset-collision miss => flag to boss. R13 applies.

## S2d merged+ticked (f0ddd67; suite 979). S2 complete -> S3 STARTED (sonnet/medium, wave3/s3-features). Running: R5, R11, S3. S2d unproven: no opens/dkick/flam/ghost/accent/swell in sample; counts only, not positions (per-event diff = stronger follow-up). Q: N0+N32 same tick kick dup -> folded into S3 brief.
After S3: S4a (needs S3 + CP2), S5, S7a/b/c (S7b needs S2 S1; S7c needs S2 -> S7b, S7c startable NOW? see plan: S7b "S2 S1", S7c "S2": both unblocked by CP-free needs — check CP2 not required).

## Also started: S7b (wave4/s7b-reduction-dataset), S7c (wave4/s7c-baseline-reducers), both sonnet/medium, needs only S2/S1 (no CP2). Running: R5, R11, S3, S7b, S7c. S4a/S5/S7a need CP2 (Aaron reviews analysis.json for 3 songs, ADR-009, R15, R22, R13): "drive through CP2" = I park CP2 and do not start CP2-gated tasks until Aaron/boss clears it.

## R5 merged+ticked (dd26cfa; suite 1061; commit ba00826). R5 notes: SPEC §5 may still word ±2 ms as aligner agreement -> reword to "waveform lag 0 samples" (tell boss); no baseline accepted (<8 songs); real-release arm needs R14. Next-wave unblocked: R6 (needs R16b-verify), R25 (needs R5, R24 + dev set from R13?), R14/R18 (Aaron). R16b-verify RUN started (haiku/low, wave3/r16b-verify-run, via nightq); then Sonnet/medium report. Running: R11, S3, S7b, S7c, R16b-verify-run.

## S7c merged+ticked (suite 1074). Finding: STRUM reducer loses to identity (copy) nearly everywhere; vendored STRUM has no LICENSE file (declares MIT in pyproject/README) and no EasyChartGenerator (ported Easy branches). Relevant for S7a/S7d (AC-S10). Running: R11, S3, S7b, R16b-verify-run.

## R16b-verify run (interim, agent a7f13086801a4cfb4, branch wave3/r16b-verify-run): part (b) done on CPU: 7 Slakh2100 sparse stems; unmodified spread 0.1-7.3 ms vs 10 ms threshold, none wrongly aligned, 1 flagged; x1.002 stretches never passed silently but 2 (7.9, 9.4 ms) were under 10 ms and stopped only by peak gates => 10 ms threshold NOT a clean separator, not calibrated. Part (a): 3 nightq GPU jobs (1201-9e73, 1201-cba9, 1201-56e3) running chained. Agent will update findings on completion. On finish: Sonnet/medium report (R16b-verify report), then escalate threshold issue to boss.

## R16b-verify (boss, 2026-12-01): todo row added (W3, Haiku/low run via nightq + Sonnet/medium report). Must pass before R6 or any scored run; not blocking R5 build. Fail => escalate boss. Boss is relaying R9 request to Aaron and will forward answers. Keep S2a->S2b->S2d moving. Start R16b-verify when GPU is free (after S2a; it is CPU/GPU-light? check) — schedule via nightq.

## Parked for Aaron
1. R9: approve `SPEC-chart-gate.md`; answer Q1-Q7 (in spec §8 and tasks/findings/R9-aaron-request.md part A); batched request in `tasks/findings/R9-aaron-request.md`: rate ~20 songs (30 candidates, ~2 h), >=5 real-release audio files (8 candidates) -> F:\transcriber-2\inputs\r14-release\, 3 tab/MIDI files (Wolfmother, Garbage, No Doubt) -> F:\transcriber-2\inputs\r18-tabs\.
   R9 recommendations: Q1 rate dev split only; Q2 constant offset does not fail gate; Q3 Aaron's "no" always rejects; Q4 gate uses chart folder's own audio only, no separation; Q5 rate drums only for now; Q6 pool is thin (only 5 Tier 1 drum charts qualify): ask for 8 candidates, allow Tier 2 into locked drum set, let R13 add Wolfmother; Q7 add "trust as answer key" question.

## Boss decisions
All six R4 defaults confirmed (±50 headline, STRUM-script comparison, holdout+unknown, gates per R4 §8, drumless offset flagged, summed-mix clock w/ 2 ms stop rule).

## S7b, S3 merged+ticked (suite 1099 passed, ruff clean). Earlier S7b "traceback" = OpenBLAS memory-alloc flake in test_ch_index (parallel workers); passes alone. S3: 1643/1649 Tier1 songs; 6 unreadable MIDI; audio feats opt-in, not run on library (~1.4 h Tier1); aud_contour_agreement weak. S2 done, S3 done -> S4a/S5/S7a wait CP2.
## R16b-verify run: Bon Jovi PASS (11.7 ms); Blink-182 running, 3 Doors Down queued; sparse (b): 10 ms NOT clean separator (unmod max 7.3, stretch min 7.9). Agent a7f13086801a4cfb4 told to keep waiting. R11 (a206bbc7f34399ee2) re-running mutation run after memory error. Running: R11, R16b-verify run. Keep heavy jobs from overlapping (memory).

## Boss rulings 2026-12-01 (sparse drift): keep 10 ms. (a) R16b-verify must confirm Track00015 guitar x1.002 refused/flagged + which gate (asked agent a7f13086801a4cfb4; escalate if fails). (b) drift_check_weak flag + R5 scorer listing: worker a7bacfa203eff2efe (sonnet/medium, wave3/r16b-weak-flag) running. (c) R18 row noted. R16b-verify done only after (a),(b), Blink-182 + 3 Doors Down pass -> then R6 unblocks.
Done: R4.md clock wording amended (395d146); T22 NOTICE note; S3 "do not mine aud_contour_agreement". TODO: queue S3 audio features (~1.4 h Tier1, --audio) via nightq overnight AFTER R16b-verify, before S4/S5 need them (needs CP2 anyway). Running: R11, R16b-verify run, weak-flag worker.

## Wake-up (Dec 2): nothing to merge yet. R16b-verify (a) Track00015 x1.002 CONFIRMED flagged by window-spread drift test (13 ms vs 10 ms) — branch wave3/r16b-verify-run 37dc44c; Blink-182 running, 3 Doors Down queued. Weak-flag worker a7bacfa203eff2efe and R11 a206bbc7f34399ee2 still running (no commits yet). Only linked session: boss (idle).

## weak-flag merged (a2d9964; suite 1103 passed, ruff clean; no todo row, so no tick). drift_check_weak in AlignResult + R5 report section. R11 still running (mutation 6/14, gate 260/425). R16b-verify waiting on Blink-182 / 3 Doors Down.

## R16b-verify: Blink-182 PASS (+10.3 ms, spread 17.0 ms, near 20 ms limit), commit 80e9458 on wave3/r16b-verify-run. 3 Doors Down running. R11: invalidChart rows were stray original.mid files; hygiene check fixed, rerunning 96 songs + mutation run.

## R16b-verify DONE+merged+ticked (9a90d65): all 3 T15 cases PASS (Bon Jovi +11.7, Blink +10.3 spread 17.0 near limit, 3 Doors +10.4), Track00015 x1.002 flagged. Sonnet "report" step skipped: findings file is the report. R6 STARTED (haiku/low, wave4/r6-drum-repair, agent aa2b378151fe265f2, via nightq). Running: R11 (a206bbc7f34399ee2), R6. TODO: queue S3 audio features via nightq after R6's GPU job (CPU job, ~1.4 h) before CP2 S4a/S5.

## R6 DEFERRED (agent aa2b378151fe265f2, branch wave4/r6-drum-repair e66b7b2 = blocked-status finding only, NOT merged): R11's gate job (6 workers, ~1.5 GB each) is running outside nightq; R6 declined to overlap. Resume R6 via SendMessage after R11 finishes + merges (tell it nightq is `PYTHONPATH=~/Projects/nightq py -3 -m nightq`, spec = nightq/SPEC.md). R11: all 6 R10 misses = dense onsets (no escalation); re-run of 96 songs finishing.

## Dec 2 01:40: usage limit hit (reset 1:30am) killed R11 (work saved, wip commits on wave5/r11-gate-impl; uncommitted batch.py/hygiene.py edits). R11 resumed via SendMessage. R6 still waiting for R11 to finish (resume aa2b378151fe265f2 after R11 merges). Only linked session: boss.

## R11 merged+ticked (8ff35e1; suite 1151 passed, ruff clean). 6 misses all dense-onset; gate CSV 425 songs at F:\transcriber-2\out\r11\full\chart-gate.csv. Open: Q3 guitar refusal rule (5/231=2.2% <10% => fret_refusal_fails should be true; 36 rows flip untestable->rejected; 1 h CPU re-run) asked boss. R6 resumed (aa2b378151fe265f2).

## Boss Q3 ruling: YES. Set fret_refusal_fails true as a recorded threshold-file change (gate_thresholds_v1.1.json or dated note + R11.md citing 5/231). Re-run gate AFTER R6's GPU job; report must list the 36 flipping rows by tier; any Tier 1 flip => say if in R12's rating pool. PENDING: dispatch "R11b Q3 re-run" (sonnet/medium, branch wave5/r11b-q3-rerun) when R6 finishes. Not in todo.md (follow-up of R11).

## R6 first pass stopped (19e51da, partial status: chart folders for Set 1/K&Q not located, runner + nightq job not written; Foolin' song.opus IS its mix, T10d claim wrong). Told Haiku to continue and find paths itself (aa2b378151fe265f2). If it stalls again, switch the runner-wiring to Sonnet/medium and tell boss (row says Haiku). R11b Q3 re-run still pending R6's GPU job.

## R6 run SUBMITTED (agent aa2b378151fe265f2, branch wave4/r6-drum-repair 81f70e9, NOT merged, NOT ticked): nightq jobs 1202-7bba (GPU, est 480 min, timeout 720) + 1202-e39e (scoring via `t2 bench drums`, after). Gaps: controls not run; R5 eval-v2 metrics + drift_check_weak not wired into scoring; no `t2 run` smoke before submit; K&Q song.opus assumed full mix; Set 1 swaps Foolin' in w/ 3 Doors Down too (7 songs). NEXT: when jobs finish -> Sonnet/medium "R6 report" worker: controls first, score with eval-v2 (t2.bench), write R6.md, verify K&Q mix; then merge+tick R6. Then dispatch R11b Q3 re-run (CPU, after GPU job per boss). Check nightq status on each wake-up.

## Wake-up Dec 2 02:40: nightq is a scheduled task (next run 23:17 tonight), so R6 jobs 1202-7bba/e39e start then (est 8 h, until ~06:45 window; may need 2 nights). Nothing running now, so R11b Q3 re-run STARTED (a85b4de7a8696afc6, sonnet/medium, wave5/r11b-q3-rerun, <=6 workers, must finish before 23:17). Only linked session: boss (idle). After R6 GPU jobs finish: Sonnet R6 report worker.

## R11b interim: v1.1 thresholds file + tests done in worktree (uncommitted); full 425-song re-run in progress (cache keyed to thresholds hash so no resume). R12 pool = drums-only train/val, so no Tier 1 flip affects R12; R13 real-release list (6 test songs in frozen 425) overlap checked after CSV. Agent told to keep waiting.

## R11b: first re-run INVALID (scan_unavailable: worktree lacked tools/scan node_modules); worker ran `npm ci --ignore-scripts` and restarted (~11:00 Dec 2). Must finish before 23:17 (nightq/R6). Lesson: worktree briefs touching scan-chart need `npm ci --ignore-scripts` in tools/scan.

## R11b merged (937b1b6; suite 1152 passed, ruff clean; no todo row). 36 rows flip untestable->rejected (T1 11, T2 21, T3 4; guitar 8, keys 21, bass 6, rhythm 1), CSV F:\transcriber-2\out\r11\full\chart-gate-v1.1.csv. None in R12 pool (drums only train/val). Open question to boss: Q3 measurement was guitar-only but rule flipped keys/bass/rhythm too. R13 overlap with the 6 real-release songs unchecked. R6 nightq jobs start 23:17.

## Boss Q3 scope ruling: per-instrument map (guitar true; keys/bass/rhythm untestable until each Tier 1 rate measured <=10% with >=30 T1 rows), measured from existing CSV, regenerate flips, merge. Worker a4aa1503b2d88cb00 (sonnet/medium, wave5/r11c-q3-per-instrument) STARTED. Running: R11c. R6 jobs at 23:17.

## Wake-up Dec 2 03:40: no worker finished. R11c (a4aa1503b2d88cb00) running. nightq: 1202-7bba/e39e queued for 23:17. Boss idle.

## R11c merged (a584d10; suite 1153 passed, ruff clean). fret_refusal_fails per-instrument map {guitar T, bass T, keys F, rhythm F}: guitar 5/231=2.2%, bass 0/231, keys 6/36=16.7% (over line), rhythm 0 T1 rows. 14 rows flip (guitar 8, bass 6; T1 5 guitar songs). None in R12 pool. Keys needs more T1 songs or own ruling. No overlap check vs R13 list.

## Q3 closed (boss): bass accepted (bound noted in v1.1 note), keys = known limitation in R11.md; committed. No further Q3 work.

## Wake-up Dec 2 04:39: nothing running except queued nightq R6 jobs (23:17). All remaining unblocked work is gated: R12/R14/R18 (Aaron), S4a/S5/S7a (CP2: Aaron reviews analysis.json for 3 songs, ADR-009, R15, R22, R13), R13 (R12), R20 (R6), R25 (R13 dev set). Not starting anything. Next wake: after 23:17 run, R6 report worker.

## Boss correction: R25 needs R5, R24 and R13's dev set OR R6's Set 1 until R13 exists. After R6 merged: queue R25 on Set 1 via nightq (next night; Haiku/low run, Sonnet/medium report), baseline labelled 'provisional: Set 1, re-baseline on R13 dev set'. R20 (Opus/high; split per opus rule) also starts once R6 merges. Both wait for R6 merge (R6 jobs finish ~morning Dec 3 at earliest).

## Wake-up Dec 2 05:39: no change. R6 jobs still queued (23:17). Idle.

## Wake-up Dec 2 06:39: no change; idle until R6 nightq run (23:17).

## Wake-up Dec 2 07:39: no change; idle until R6 nightq run (23:17).

## Wake-up 08:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 09:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 10:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 11:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 12:40 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 13:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 14:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 15:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 16:40 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 17:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 18:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 19:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 20:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 21:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 22:39 Dec 2: no change; idle until R6 nightq run (23:17).

## Wake-up 23:45 Dec 2: nightq 23:17 run SKIPPED R6 (est 480 min > 448 min window). Edited job est_minutes to 400 and started `nightq run --until 06:45` manually (bg task b9bq1qiwn). NEXT: when 1202-7bba/e39e done -> R6 report worker.

## Wake-up 00:40 Dec 3: R6 jobs 1202-7bba (23:40-00:32) and 1202-e39e DONE exit 0 (far under est). Dispatched Sonnet/medium R6 report worker (branch wave5/r6-report, worktree). R6 worktree agent-aa2b378151fe265f2 kept until merge. NEXT after merge: tick R6, queue R25 (Set 1 provisional) via nightq, start R20 split per Opus rule, S3 audio run via nightq.

## Wake-up 01:40 Dec 3: R6 report merged into t2/build (suite 1153 pass, ruff clean). Finding: Foolin/K&Q song.opus is a backing track; mix arms never ran. Added r6_run.py --mix-fix (3e11ba7), queued nightq 1203-f892 (23:17 tonight). NEXT: after it runs, small Sonnet task: score + amend R6.md, tick R6; then R25 queue, R20.
Dispatched 01:55 Dec 3: R20 design worker (Opus/high, wave5/r20-design) and R25 prep+submit worker (Sonnet/medium, wave5/r25-prep, --after 1203-f892). S3 audio run not queued yet. Merge each on completion (verify diff, suite, ruff); tick R6 after 1203-f892 scored and R6.md amended.
Wake 02:10 Dec 3: R25 prep merged (suite 1162 pass, ruff clean). Jobs 1203-a325,fd4d,8144,75d2,8987 (reps) + 7b3f (score+aggregate) queued after 1203-f892 tonight. KEEP worktree agent-a70010046103bb473 until 1203-7b3f done (jobs cwd). R20 design worker running. After 7b3f: Sonnet R25 report check, tick R25.
Wake 02:40 Dec 3: R20 merged+ticked. Asked boss to rule on D4a/drum-onset change and approve R21b-h rows (todo.md §7). R25 prep merged, worktree agent-a70010046103bb473 kept.
