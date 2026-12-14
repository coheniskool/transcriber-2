# S4d conflicts and rule review (wave13/s4d)

Done. Nothing is resolved: every conflict waits for Aaron (AC-S8).

## Built
- `engine/scripts/s4d_rules.py`: reads S4b's mining output and S6a's output (read only), writes both outputs below;
  `--check` fails if they are not what the inputs give. Refuses to run if the mining signature, the S6a signature
  and the current code's `mine.signature()` differ (all three are `5e39540040ac8838`). About 15 s.
- `engine/t2/charts/rules/complete.yaml` (2.0 MB, generated, do not edit): 635 rules = 68 published + 567 mined
  (after S6a: 335 mined, 98 guideline, 134 prior). Published support and real examples come from S4b's
  `published-support.yaml`; strength, severity and S6a notes from S6a's demoted copies (the script checks the two
  agree on everything else). Mined rules got their failing examples added from `support.json` (S4b wrote passing
  ones only). Every real example names the song (artist - title). Passes `rules.validate_file` and `load_rules`;
  every rule has support and at least one real example. `published.yaml` is untouched (S6a's signature check).
- `engine/t2/style/conflicts.yaml`: the conflict and artefact spec (my judgement); `docs/chart-style-conflicts.md`
  is rendered from it with the mining numbers, so every number in the document is from the data.
- `engine/tests/unit/test_s4d_rules.py`: 5 tests (complete file validates; every rule has support and a real
  example; published strength, status and check unchanged; every conflict has a pointer in the rule file and a
  section in the doc; demotion evidence labels).

## Conflicts (docs/chart-style-conflicts.md)
13 conflicts, ranked: 4 high (C01 orange/blue on Medium and Easy, C02 Medium/Easy sustain gap, C03 which notes get
sustains, C04 C3 thinning tips), 6 medium, 3 low; 2 cosmetic (C12, C13) plus a near-miss table (24 cells in 8 rules,
one blanket question). Each has rules, reading, per-cell table (Tier 1, Rock Band, Guitar Hero, eras with 30+
charts, onset compliance with Wilson LB, Tier 2), 3 example charts that break it, S6a test line, question and
recommendation. Answer format: `C01 b, C02 b, ...`.

## S6a demotions
All 167 applied as briefed (strength or severity, reason in `notes`). Each also says how much it carries: weak
when train lies inside the test Wilson 95 % interval (AC-S2) or the false-positive rate's lower bound is at or under
3 % (AC-S3). Result: 135 weak, 32 firm. The test split is 31 gate-passed Tier 1 songs (152 locked excluded), noisy;
stated in the YAML header, every demotion note and the doc.

## Findings
- C01 is an era split, not only lineage: lane consistency on guitar Medium is RB1 0 %, RB2 15 %, RB3 100 %, GH 0 %.
  S4b mined "no orange on Medium" as a Guitar Hero `mined` rule, the direct opposite of the published C3 rule.
- `pub.drums.all.sp_not_touching_fill`: Rock Band 17 % (8 to 23 % per era); its Guitar Hero 98 % is empty (Neversoft
  drums have no fills). Recommend a re-count with the strict "overlap" reading before Aaron decides (C06).
- Artefacts (step 3, notes only, nothing changed): A1 101 rhythm records from one Tier 1 chart; A2 11 keys records
  from under 30 charts; A3 38 records implied by published rules; A4 37 Easy chord-shape records implied by no
  chords on Easy; A5 12 "sustain >= 1/4 beat" records that measure the .mid cutoff; A6 24 "no taps / no opens"
  (capability); A7 2 GH "toms <= 1" (no tom markers); A8 245 Rock Band "conventions" with no Guitar Hero data.
  A1/A2 suggest a minimum of 30 Tier 1 charts per mined level (an S4b change).
- `pub.vocals.phrase_capital` on harm2 (28 %) is probably the reading of harmony phrase starts (C13).

## Checks
- `python scripts/s4d_rules.py --check`: exit 0 (outputs reproducible).
- `pytest tests/unit -q`: 2207 passed, 3 skipped, 1 deselected, 298 s.
- `ruff check .`: 3 errors, all in `scripts/r33_eval.py` (pre-existing). New files ruff-formatted.

## Not done / follow-ups
- Aaron answers C01 to C13 and N; then a follow-up applies the answers to `published.yaml` (which reruns S4b and
  S6a, since the signature includes it) or to the writer/reducer settings.
- C06 re-measure; A1/A2 minimum-chart fix in `mine.classify`; a larger S6a test split would settle the weak demotions.
