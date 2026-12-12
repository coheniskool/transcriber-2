# S4a: rule schema and published-rule catalogue (2026-12-11)

Branch `wave9/s4a` (from `t2/build`). Opus 5.5, xhigh. Nothing mined; no GPU; library and data read-only.

## Built
- `engine/t2/style/rules.py`: the rule record (spec section 4 fields: id, statement, instrument, difficulty, scope,
  applies_when, check, params, threshold, severity, strength, status/unclear_reason, lineage, source with exact
  quote, support, examples, conflicts, template) as a JSON Schema plus a validator. `check` and `applies_when` are
  Python-syntax expressions over a fixed vocabulary per scope (`VOCAB`: onset, track, phrase, song; every name has
  a written definition S4b implements on the event model). `check_expression` whitelists AST nodes, names and
  functions; `evaluate` walks the tree (no code execution). Every published rule carries a synthetic pass and a
  synthetic fail; the validator evaluates them, so each check is shown to accept and reject (seed for AC-S4).
  Also `validate_templates` / `load_templates` (every swept expression is checked).
- `engine/t2/charts/rules/published.yaml`: 15 sources, 11 format facts, **68 published rules**, 19 STRUM claims.
- `engine/t2/style/templates.yaml`: 40 mining templates for spec section 3 (18 rule, 21 prior, 1 feature
  threshold), linked to the published rules and STRUM claims they re-test; `do_not_mine: aud_contour_agreement`.
- `engine/t2/style/bins.yaml` + `bins.py`: conditioning bins (tempo, genre, stem activity), fallback rule, strata
  (lineage, era) for S4b.
- `engine/tests/unit/test_style_rules.py`: 57 tests.

## Sources read (accessed 2026-12-11)
C3 docs: https certificate expired that day, fetched over http. Read in full: Guitar and Bass Authoring
(oldid 1275), 5 Lane Keyboard Authoring (1276), Drum Authoring (1274), Vocal Authoring (1288), Overdrive and Big
Rock Endings (1289), Overdrive Authoring (1280), Common Authoring Mistakes (1282), Guitar/Bass Review Process (1008),
Drum Review Process (46), Magma Compilation Errors (1284), Harmony Authoring (1278), Practice Sections (139),
Unison Phrase Setup (1279), all under `http://docs.c3universe.com/rbndocs/index.php?title=...`.
GuitarGame_ChartFormats at commit `3d36405` (CC0): .mid and .chart 5-Fret-Guitar, .mid and .chart Drums, song.ini
Standard-Tags, Clone Hero song.ini tags, Rock Band Guitar and Drums. scan-chart 8.0.3 source
(`chart-scanner.ts`, `notes-parser.ts`) from R7's installed package. STRUM `c3_rules.py`, `chart_postprocess.py`,
plus the C3 claims in `guitar_bass.py` and `batch_pipeline.py`.

**Quote check:** a one-off script compared all 174 quoted passages (rules, facts, STRUM claims) with the fetched
pages and the scan-chart source, whitespace-normalised: **174 found, 0 missing**. The STRUM claim quotes are
re-checked by a unit test against `vendor/strum`. Doc copies are not committed (C3 pages carry no licence).

## Catalogue
68 rules: 49 settled, **19 unclear**; severity 2 error (drums three hands; onsets 15 ms apart), 43 warning, 23 info.
Covers guitar, bass, keys and drums at all four difficulties, vocals, star power, solos, fills and song-level checks.
Errors only where Clone Hero gameplay breaks (SPEC 4.2.6); Rock Band-only breakage (overlapping notes) is a warning
with the reason. Vague guidance (fill every 4 bars, OD every 40 beats, kicks halfway between Medium and Expert,
orange placement priorities) is not a rule: it is quoted in the templates as `guidance` for mining.

Unclear (each with its reason in the YAML): `pub.scan.fret.medium_no_orange`, `pub.scan.fret.easy_no_orange_blue`,
`pub.keys.hard.no_green_orange_chord` (sources contradict), `pub.gb.all.sustain_gap_16th`,
`pub.gb.expert.sustain_min_length`, `pub.gb.hard.quick_green_orange_jump`, `pub.gb.medium.quick_wide_jump`,
`pub.gb.medium.strong_quarter_beats`, `pub.gb.hard.thin_fast_eighths`, `pub.gb.all.quantized`,
`pub.keys.medium.chord_spacing`, `pub.keys.medium.short_sustain_removed`, `pub.drums.medium.no_offbeat_kick`,
`pub.drums.medium.no_kick_snare_between_timekeeping`, `pub.drums.medium.quarter_timekeeping_fast`,
`pub.drums.medium_easy.one_kick_per_measure_fast`, `pub.drums.all.fill_ends_on_note`, `pub.sp.all.not_near_end`,
`pub.song.leading_silence`.

## STRUM claims (19): 6 agree, 4 partly, 5 differ, 4 unsupported
- Agree: Expert 3-note G+O ban; Hard and Medium chord bans; Easy no chords; 2-hand cap; cymbal/tom same lane.
- Differ: sustain threshold docstring (says 1/4 note, 1/2 under 100 BPM; C3 says dotted 8th, 8th under 100 BPM;
  code uses 0.75 beat at every tempo); HOPO "1/12 of a beat" (C3 1/16 note, CH 65/192 or 1/3 beat; code also
  clamps to 100-200 ms); reducer "C3 rules" (4-fret caps, no Medium chords, no Easy HOPOs: none in C3, which keeps
  all five lanes and requires every Expert lane lower down); bass "no chords per C3" (C3 applies chord rules to
  bass); single tom per onset (C3 charts tom flams as two toms).
- Partly: gap uses the 1/32 minimum, not the 1/16 "standard" its docstring says; sustain comment right, code only
  the >100 BPM branch; no HOPO after a chord (CH makes one); quantize grids down to 1/192.
- Unsupported: 80 ms short note, 5 ms chord merge, 30/20 ms same-lane gap, close-hands window. Templates
  `drum_same_lane_min_gap`, `drum_two_tom_onsets`, `drum_close_hands_window` test the open ones on the gold set.

## Bins (bins.yaml)
- Tempo (song `bpm_median`, as written): `<100 | 100-120 | 120-140 | 140-160 | >=160`, every edge anchored on a C3
  threshold. Tier 1 songs: 397 / 335 / 425 / 240 / 246 (6 unknown).
- Genre: song.ini genre to 7 families by ordered keywords + `other`. Tier 1: rock 538, alternative 350, metal 258,
  pop_dance_urban 238, punk_emo 112, country_blues_folk 88, prog_psych 41, other 24; Tier 1 train: other 16 (falls
  back), prog_psych 41, country_blues_folk 54 (thin).
- Stem activity (**provisional**, not in features.parquet; S4c computes): per part stem, share of frames within
  30 dB of the stem's p95 RMS (sparse < 0.4 <= partial < 0.75 <= full) and section energy vs song median
  (quiet < -4 dB <= normal < +2 dB <= loud); `unknown` without stems.
- Fallback: a slice under 30 train songs after the artist cap uses pooled Tier 1 and says so; at most two
  dimensions crossed; edges moved on dev only.
Counts measured 2026-12-11 on features.parquet / ch-index.parquet (read-only), all splits, before the artist cap.

## Checks
- `pytest tests/unit/test_style_rules.py`: 57 passed.
- Full `pytest -q` from engine/ (PYTHONPATH=., main repo venv): **1578 passed, 3 skipped, 6 deselected** in 237 s
  (baseline before this task 1521 passed; +57 new). The machine was out of commit memory for a while (another
  worker's S5 job); runs that died with MemoryError were retried, not counted.
- `ruff check t2 tests`: clean; `ruff format` applied to the new Python files. `ruff check .` (whole engine/)
  reports 3 errors in `engine/scripts/r33_eval.py`, which this task did not touch (pre-existing on `t2/build`,
  from R33's commit 476eef1); earlier reports (R29, R30) also ran `ruff check t2 tests`.

## Not done
- Moonscraper and Editor on Fire convention docs (spec 4.1) were not read: the brief named C3/RBN and CH format docs;
  one search found no EOF authoring-check page.
- Real examples per rule (song + timestamp) and `support`: S4b/S4d, by design.
- Pro keys, pro guitar, harmonies overdrive matching, BRE rules: not written (not generated, BRE off in T17f).

## Findings
1. C3 contradicts itself on the sustain gap: the authoring page says at least 1/32 (1/16 standard), Common
   Authoring Mistakes says at least 1/16. Recorded as one settled (1/32) and one unclear (1/16) rule.
2. scan-chart and C3 disagree on lane use: scan-chart rejects any orange on Medium and orange/blue on Easy (all
   5-fret parts, keys too) and green+orange on Hard keys; C3 requires every Expert lane on every difficulty and lets
   keys use any colour and chord. Possibly a Guitar Hero vs Rock Band convention; S4b should mine per lineage;
   Aaron decides (S4d).
3. scan-chart's leading-silence check uses 1000 ms in code but its description says 2000 ms; Rock Band's Magma
   needs 2.5 s.
4. Severity differs from R7's `scan.py` map: 5-note chords and Hard/Medium/Easy 2x kicks are warnings here
   (playable), errors in scan.py. T19 should pick one mapping.
5. scan-chart's 40 ms sustain gap is fixed; C3's 1/32 note is tempo-relative; they match only near 190 BPM.
6. C3 trill/tremolo/roll markers on Medium/Easy (velocity 40 or lower) make Magma fail, while our encoding table
   reads Medium 21-40 and Easy 21-30 (from scan-chart); kept as a format fact, not a rule.
