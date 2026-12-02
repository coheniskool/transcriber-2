# R16b-verify run: real-song T15 re-run and sparse-stem threshold check (2026-12-01)

Scope: the two Done-when items of R16b that were not run there. Part (a) is GPU work through nightq; part (b) ran on CPU. Raw outputs live outside git under `F:/transcriber-2/out/r16b-verify/`.

## Part (b): sparse stems, 10 ms drift threshold (CPU, done)

Input: Slakh2100 `slakh_flac/test` (`F:/transcriber-2/datasets/slakh/slakh_flac/test`). One stem per track, the first track (in name order) with a drums, bass, guitar or keys stem of 16 to 95 hits. 7 stems found from the first tracks scanned (requested 8; the scan ended when no more qualified). Each stem: unmodified (its own MIDI, expected offset 0 = MIDI clock, so `biased` means render latency, as in R16) and the same MIDI stretched x1.002 (`stretch_midi`). Threshold = `_spread_tol` for under 96 hits = 10 ms.

Command (from `engine/`):
`.venv/Scripts/python.exe F:/transcriber-2/out/r16b-verify/sparse_check.py 8`

Raw rows: `F:/transcriber-2/out/r16b-verify/sparse/sparse_rows.json`. Script: `F:/transcriber-2/out/r16b-verify/sparse_check.py`.

| Track / stem | Part | Hits | Case | Window spread (ms) | Threshold (ms) | Outcome | Message |
|---|---|---|---|---|---|---|---|
| Track01876 S14 | guitar | 41 | unmodified | 0.3 | 10 | flagged | estimators differ by 25 ms |
| Track01876 S14 | guitar | 41 | x1.002 | 12.4 | 10 | flagged | drifts 12 ms across the song |
| Track01878 S07 | guitar | 33 | unmodified | 0.1 | 10 | biased | constant +40 ms latency (expected, not an error) |
| Track01878 S07 | guitar | 33 | x1.002 | 11.3 | 10 | refused | no clear peak (ncc 0.207, ratio 1.32) |
| Track01886 S06 | keys | 80 | unmodified | 1.0 | 10 | aligned | |
| Track01886 S06 | keys | 80 | x1.002 | 43.9 | 10 | refused | no clear peak (ncc 0.097) |
| Track01887 S03 | keys | 47 | unmodified | 0.5 | 10 | aligned | |
| Track01887 S03 | keys | 47 | x1.002 | 34.0 | 10 | flagged | drifts 34 ms |
| Track01889 S08 | guitar | 29 | unmodified | 0.9 | 10 | aligned | |
| Track01889 S08 | guitar | 29 | x1.002 | 46.2 | 10 | flagged | drifts 46 ms |
| Track01892 S07 | guitar | 64 | unmodified | 1.1 | 10 | aligned | |
| Track01892 S07 | guitar | 64 | x1.002 | 7.9 | 10 | refused | ambiguous between beat multiples (ratio 1.00) |
| Track01893 S11 | guitar | 66 | unmodified | 7.3 | 10 | aligned | |
| Track01893 S11 | guitar | 66 | x1.002 | 9.4 | 10 | refused | no clear peak (ncc 0.245, ratio 1.57) |

Reading:
- Unmodified stems: window spread 0.1 to 7.3 ms (max 7.3 against 10, a 2.7 ms margin; R16b had 3.5 ms on one stem). No unmodified stem was WRONG. Track01876 S14 unmodified was **flagged** (estimator disagreement 25 ms), a false flag, not a refusal. Track01878 is `biased` by design of the base case.
- x1.002 stretches: spread 7.9 to 46.2 ms. No stretch was reported `aligned`, so none passed silently. Four of seven were caught by the spread test (flagged, 12 to 46 ms). Track01892 (7.9 ms) and Track01893 (9.4 ms) are **under** the 10 ms threshold and were stopped only by other gates (ambiguous peak, no clear peak). Track01878 (11.3 ms) was refused by a peak gate, not the spread test.
- So the 10 ms threshold is not a clean separator on sparse stems: unmodified max 7.3 ms and x1.002 min 7.9 ms overlap in the 7.3 to 9.4 ms range. Safety on these stems depends on the ncc, peak-ratio and ambiguity gates, which are also calibrated on a few stems. Verdict on the threshold: **PASS for no silent pass in this set; NOT calibrated** (7 stems, one `flagged` false positive).

## Part (a): T15 real-song re-run through nightq (GPU)

Commands, one per song, run as nightq jobs (chained with `--after`, one GPU job at a time, `est 14`, `timeout 45`):

    t2.exe run F:/transcriber-2/out/t15/_mix/<slug>.flac --out F:/transcriber-2/out/r16b-verify/<slug> --reference-chart "M:/_Organized/Songs/<chart folder>" --override-parts drums

(`t2.exe` = `engine/.venv/Scripts/t2.exe`; chart folders are the ones recorded in the T15 `analysis.json`.)

| Song | nightq job id | Output | Result |
|---|---|---|---|
| Bon Jovi - Lay Your Hands on Me | 1201-9e73 | `F:/transcriber-2/out/r16b-verify/bon-jovi-lay-your-hands/analysis.json` | **PASS** (job done, exit 0). Offset +11.7 ms, method gap 0.43 ms, residual median 9.0 ms, window spread 13.5 ms; all within 20 ms. |
| Blink-182 - Stay Together for the Kids | 1201-cba9 | `F:/transcriber-2/out/r16b-verify/blink182-stay-together/analysis.json` | **PASS** (job done, exit 0). Offset +10.3 ms, method gap 1.83 ms, residual median 7.7 ms, window spread 17.0 ms; all within 20 ms (checked by hand). |
| 3 Doors Down - When I'm Gone | 1201-56e3 | `F:/transcriber-2/out/r16b-verify/doors-when-im-gone/analysis.json` | QUEUED (after 1201-cba9). The nightq scheduled task (`run --until 06:45`, next start 23:17) will pick it up if the runner is not active. Result pending. |

Runner notes: the first `nightq run --once` processed only 1201-9e73 and exited (`--once`). A second `nightq run` restart failed with exit 127 (the command was not found in that shell). Blink-182 nevertheless shows running, so a runner is active; check `python -m nightq list` for the state.

Bon Jovi's `aligned_within` flag is not stored in analysis.json (the align block has `xcorr_offset_s`, `method_gap_s`, `residual_median_s`, `window_spread_s`, `ncc`, `peak_ratio`, `match_rate`). The PASS above was checked by hand against the 20 ms limits, not read from the flag.

Pass criterion as in T15: offset within 20 ms, estimators agree, residual median and window spread within 20 ms. Comparison (T15, 2026-11-13): offsets +12.1, +8.5, +10.8 ms; window spread 13.5, 17.0, 4.1 ms.

The Bon Jovi job logged a non-fatal `vocals` detector error (`mkl_malloc: failed to allocate memory`), which is outside the drum alignment. Drum lane was replaced from the reference chart (`source: reference`).

## Boss ruling: Track00015 guitar x1.002 (the original WRONG case)

Threshold kept at 10 ms for under 96 hits. Source: `F:/transcriber-2/out/r16/b15.json` (R16b rerun).

- Outcome: **flagged**, not aligned. Message: "aligned but not within 20 ms: offset drifts 13 ms across the song".
- Gate that does it: the **window spread (drift) test** in `aligned_within`. Spread 13.5 ms is above the 10 ms sparse tolerance (`_spread_tol`), so the case is not reported as tight.
- Status: **PASS** (refused or flagged as required; no silent pass).

## Not done

- Part (a) results were not yet in when this file was written; the table above is updated when the nightq jobs finish.
- Only 7 sparse stems (not 8), from Slakh2100 test tracks. Slakh stems are rendered MIDI, not real tabs.
- No threshold was changed.
