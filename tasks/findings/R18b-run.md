# R18b-run: the tempo-following tab aligner on real MIDIs (2026-12-06)

Branch `wave7/r18b-run` (from `t2/build`). CPU only, no GPU, no nightq, nothing pushed. Dev data only: Black Dog and Gallows Pole MIDIs (`F:\transcriber-2\inputs\r18-tabs`), library stems (`M:\_Organized\Songs`). Code: `engine/scripts/r18b_run.py` (runner), `r18b_ownstem_diag.py`, `r18b_ownstem_diag2.py` (item 4); one fix in `follow/metrics.py` (below). Raw rows: `tasks/findings/R18b-run/` (copy of `F:\transcriber-2\out\r18b-run\v3\`; the MIDIs and audio stay on F: / M:). Principle kept: tabs give content, never timing. Everything below is sequence agreement, interval agreement, section coverage, kappa against a null; timing error appears only as a diagnostic, and no tempo comparison or strict-ms match is reported as quality. **Every threshold is still the dev-tuned value (kappa 0.30 / 0.30, null margin 0.05, null_k 21); none was changed.**

How the real path was driven. `apply_overrides` with `kind="tab"` specs built by the same `specs_from_run_args` that `t2 run --tab` uses (all three parts of one file in one call, so the warp is joint). The `AnalysisFile` was built from the **cached detector output** of an earlier R18b-run attempt (`F:\transcriber-2\out\r18b-run\detect\{Black_Dog,Gallows_Pole}.json`: the vendored strum detectors on the library stems, CPU; read, not regenerated) with the library stems as `stems.*`. Single-part cases also went through the CLI itself (`t2 override apply ... --report`). `t2 run` stems-input was not run (needs GPU separation).

## VERIFIED

### 1. Per part, real path, joint warp, detector in the loop (null_k 21, coarse null)

Final numbers are after the metrics fix (section 6). Kappa, z, excess are audio-only, null-based. "Seq" is sequence agreement (placement x content agreement) on audio evidence; "det" is lane agreement against the detector's drum hits (drums only).

| Song / part (track) | events | kappa | null z | excess over null p95 | placement | seq (audio) | seq (det) | interval | rhythm ratio | section coverage | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Black Dog drums [2] | 707 | 0.617 | 20.8 | +0.459 | 0.935 | 0.699 | 0.690 | n/a | 0.830 | 0.878 (5 uncovered) | accepted |
| Black Dog bass [3] | 651 | 0.328 | 6.1 | +0.223 | 0.965 | 0.433 | none | n/a | 0.723 | 0.385 (24 uncovered) | accepted |
| Black Dog guitar [4] Guitar 1 (auto-follow) | 687 | 0.615 | 12.4 | +0.508 | 0.991 | 0.716 | none | n/a | 0.719 | 0.795 (8 uncovered) | accepted |
| Gallows Pole drums [12] | 701 | 0.363 | 2.8 | +0.122 | 0.813 | 0.502 | 0.164 | n/a | 0.631 | 0.0 (12 of 12 uncovered) | accepted |
| Gallows Pole bass [10] | 530 | 0.807 | 18.5 | +0.634 | 1.000 | 0.872 | none | n/a | 0.875 | 1.000 | accepted |
| Gallows Pole guitar [7] 12 string (auto-follow) | 895 | 0.556 | 10.4 | +0.430 | 0.999 | 0.733 | none | n/a | 0.709 | 1.000 | accepted |

Song level: Black Dog mean kappa 0.520, song null z 22.9 (excess +0.437); Gallows Pole 0.575, z 22.6 (+0.435). Both songs accepted.

Reproduction of the design spike (target +-0.03): Black Dog drums +0.043 (0.574 to 0.617), bass -0.029, guitar +0.030; Gallows Pole drums **-0.056** (0.419 to 0.363), bass -0.005, guitar -0.012. Two drum parts are outside the tolerance. Not investigated beyond noting that the build's matching differs from the spike's; both stay far above their nulls.

Interval agreement is **n/a for every part** (see NOT MEASURED).

### 2. Uncovered spans are reported, not forced

- **Gallows Pole tail 227-306 s.** The warp maps the 267 s tab onto audio 1.1 to 227.4 s (local ratio 0.77 to 1.04, median 0.82). All three parts report an audio-only span `[227.3, 304.3]` (guitar `[227.3, 305.9]`). Nothing is stretched over it: of the detector events after 227 s (drums 590, bass 536, guitar 592) the merged output keeps drums 592, bass 538, guitar 596, i.e. the detector's own events, plus 2 to 4 matched tab events at the edge. So the tail is the detector's output, untouched. Whether the tail holds music the tab simply lacks (extra verses) or something else was **not listened to**; the detector found hundreds of events there, so it is not silence.
- **Gallows Pole drums 17-127 s.** The drum span `[17.2, 127.2]` is uncovered too: the first merged drum event is at 127.2 s. This matches the song (the drums enter late); 131 tab-only drum events were not emitted. By ear: not checked.
- **Black Dog.** Audio-only spans `[90.5, 102.2]` (11.7 s) and `[207.5, 218.4]` (10.9 s) in all three parts, plus the lead-in `[4.4, 16.9]` (the tab's first events map at 16.9 s). The merged output has exactly those gaps (no event emitted into them) and the detector has none there either.
- Tab-only events are never emitted (drums: 46 in Black Dog, 131 in Gallows Pole), and each leaves a `tab_not_heard` review span.

### 3. R18 defects, end to end

| Defect | Result |
|---|---|
| Pad-voice `keys` pick (Gallows Pole [3] voice, program 95) | **Fixed.** `--tab keys` refuses and lists the 8 candidates; nothing is picked. (The pad voice is still listed among candidates, which is the intended "refuse with candidates".) |
| Mandolin counted as guitar | **Fixed.** `guitar` on Gallows Pole now refuses between [7] 12 string and [8] g2 only; the mandolin [4], banjo [5] and voices are not candidates. Forced by name (`--track mandolin`) it follows and is refused on content (kappa 0.236, excess +0.010). |
| Tie-guitar refusal with candidates | **Works.** CLI text names `[4] Guitar 1 ... [5] Guitar 2` (and `[7] 12 string`, `[8] g2`) with program and note count and says "Pass --track guitar=INDEX\|NAME". |
| `--track guitar=auto-follow` | **Works, through the CLI.** Black Dog picks Guitar 1 (kappa 0.571 vs 0.432 for Guitar 2, gap 0.14 >= 0.10). Gallows Pole picks 12 string (0.533 vs 0.168 for g2). Single-part follows, so no joint help. The GP pick passes the null by only +0.103 (relabel null p95 0.430, sd 0.133); in the joint run the same part is z 10.4. |
| Black Dog bass chart near-threshold refusal | **Fixed.** CLI `override apply --part bass --chart`: applied, ncc 0.241 (< 0.25), peak ratio 1.165, match 0.991, method gap 1.25 ms, spread 7.5 ms. The bass **tab**: accepted alone (kappa 0.350, z 9.2, excess +0.245) and jointly (0.328, z 6.1, +0.223); 0.328 is only 0.028 above the kappa floor 0.30, so it is the closest accepted part to the floor. |

### 4. Why the Stairway To Heaven and Viva la Vida own-stem charts only reach kappa 0.24 / 0.22

Diagnostics only (null off, `scripts/r18b_ownstem_diag*.py`); thresholds not touched.

- **Stairway: cause found, the silent lead-in.** The chart's first drum hit is at 264.7 s and the drum stem is silent until about 265 s (stem RMS 0.000 in every 10 s bin before 270 s). The tab has 264 s of silence at the front; silent-to-silent frames cost nothing, so the open-ended DTW drifts through the lead-in on the slope limit (local ratio median 0.58, 11% of windows pinned) and the drums enter on a bad path: sections at audio 152-245 s show placement 0.0 to 0.06, and only 3.8% of sections are covered. **Cutting both the tab and the stem at 262.7 s (2 s before the first hit) gives kappa 0.556, placement 0.929, section coverage 0.769** (was 0.239 / 0.424 / 0.038). So the low number is an alignment-start artefact of long silence, not a chart or separation problem. A lead-in trim (or a silence-aware start) in the aligner would remove it; that is a code change for Aaron to decide, not made here.
- **Viva la Vida: partly explained, not fully.** Where the path is right (audio 95-173 s) placement is 0.83 to 1.0 but audio content agreement is only about 0.5, and the chart's lanes carry little band information: of 244 events in covered sections 160 are the single lane 0 (kick), whose strongest band is the expected low band only 66% of the time, and chance is 0.44 (Black Dog 0.29), so kappa is small even when events are placed correctly. On top of that 30% of the windows are pinned at the slope limit and several 12 s stretches (audio 173-185 s) are unplaced (structure mismatch or a quiet bridge; not listened to). Whether the chart lanes are weak or the stem (orchestral percussion) breaks the three-band evidence cannot be separated without an independent lane source.
- Black Dog drums, same diagnostic: lane 2 argmax is the expected band 76%, lane 0 (kick) 82%, mixed lanes 71 to 88%, chance 0.29, kappa 0.625.

### 5. Margin re-measure (new negatives, thresholds unchanged)

Negatives added in this run (full 21-replicate null, audio only unless noted): each MIDI (3 parts, joint) against Stairway, Whole Lotta Love, Viva la Vida, the other Led Zeppelin song's stems and white noise (10 file-level negatives); decoy tracks as a single part against the part's own stem (Black Dog Guitar 2 as bass, Vocal as guitar; Gallows Pole mandolin, banjo, backing (27 notes, not rated), voice x2, g2 as guitar).

| Negative | song mean kappa | song excess | parts: kappa (excess) |
|---|---|---|---|
| BD MIDI vs Stairway / WLL / Viva / GP / white | -0.041 / 0.038 / 0.070 / 0.088 / 0.142 | -0.264 / -0.059 / +0.014 / -0.038 / -0.061 | worst part: BD drums vs white noise 0.374 (-0.164); BD bass vs GP +0.065 |
| GP MIDI vs Stairway / WLL / Viva / BD / white | -0.115 / 0.043 / 0.063 / 0.145 / 0.112 | -0.299 / -0.038 / -0.042 / +0.002 / -0.018 | worst part: GP guitar vs BD 0.188 (+0.020); GP bass vs Viva +0.025 |
| Decoys alone (7 rated) | 0.034 to 0.236 | -0.106 to +0.095 | BD Guitar 2 as bass kappa 0.201, excess **+0.095**; GP mandolin 0.236 (+0.010) |

Margins:
- **Song level**: smallest accepted song excess **+0.245** (Black Dog bass alone; the two 3-part songs are +0.435 / +0.437). Largest refused file-level excess **+0.014** (BD vs Viva), +0.002 (GP vs BD). Gap about 0.23. The song-level mean-kappa floor: smallest accepted 0.328 (BD joint 0.520, GP joint 0.575), largest refused 0.257 (Gallows Pole bass alone).
- **Part level**: smallest accepted part excess **+0.103** (GP guitar alone, auto-follow; joint run: +0.122 GP drums). Largest refused part excess **+0.095** (Black Dog Guitar 2 as bass; refused by the 0.30 kappa floor, 0.201). The null margin alone (0.05) would **not** have refused that decoy; the floor does. The two rules are both needed, and the part-level gap between them is 0.008 in excess and 0.07 in kappa (0.328 accepted vs 0.257 refused): thin.
- **A real part refused when alone**: Gallows Pole bass alone, kappa 0.257 (excess +0.043), refused; the same part in the joint warp is 0.807. Single-part tab files remain the risky case (as the design said).
- Kappa-only (old rule) would also separate these only with the 0.30 floor; the highest refused part kappa 0.374 (BD drums vs white noise) is above the lowest accepted 0.328, so part kappa alone does not separate parts; the null excess and the song mean do.

Thresholds stay dev-tuned. This adds about 20 negatives on 2 right songs; the accepted side is still only 2 songs (6 parts) plus 3 single-part runs.

### 6. One code fix, found by this run

`follow/metrics.py` `part_metrics`: a content source that carries nothing for the part is no longer a content source. The cached detector's bass and guitar notes are 5-fret gems with `pitch = None`; counting that detector made every pitched part show **detector agreement 0.0 and section coverage 0.0** (every section uncovered) even at kappa 0.81, because the section test uses the most specific source. Now a detector with no pitched notes (or, for drums, no hits) is omitted, so pitched parts use audio evidence for sections: Black Dog bass 0.385, guitar 0.795; Gallows Pole bass 1.0, guitar 1.0. Kappa and accept/refuse verdicts are unchanged (they are audio-only). New unit test `test_a_pitchless_detector_is_not_a_content_source`. The three CLI single-part reports (`tasks/findings/R18b-run/cli/`) predate the fix and still show the old zero coverage for pitched parts; the joint `bd-joint`/`gp-joint` rows were rerun (pre-fix rows kept in `prefix/`).

## NOT MEASURED

- **Interval agreement, for every part.** It needs a pitch source; the detector's bass/guitar gems carry no pitch and no chart pitches exist. The "detector" agreement of pitched parts was a misleading 0.0 before the fix; it is now absent, not zero. Pitched content is therefore judged only by the audio chroma, and sequence agreement for bass/guitar is audio-only.
- **Lane agreement for pitched parts and Gallows Pole drums against a chart** (no chart: the library entry has no drum notes). Gallows Pole drum detector-lane agreement is 0.20 (seq 0.164) against the tab; which side is wrong is unknown.
- **Pitch-to-lane**: merged bass and guitar tracks contain the tab's pitched notes **and** all the detector's pitchless gems (design: gems are "events the follower never saw" and always stay). The part therefore holds both: bass 628 matched + 1044 detector = 1672 notes, guitar 2085, Gallows Pole guitar 5261 (895 tab events). This is the documented design gap (no pitch-to-lane reducer), but a consumer sees every note doubled. Decision for Aaron.
- **By ear**: nothing listened to (the Gallows Pole tail, the Black Dog gaps, the late drum entry, the Viva la Vida 173-185 s stretch).
- **Full-fine null on real files** (coarse-only null throughout, as in R18b-null); null K sensitivity; other seeds.
- **Fresh detector output.** The detector JSON is the earlier attempt's cache; it was not regenerated. No `t2 run` end to end (GPU).
- **Synthetic S1a to S1c on real stems** (design test plan): not rerun here; `tests/unit/test_follow_null.py` covers the synthetic side.
- **Structure jumps/repeats**: the Gallows Pole tail and Viva gap are consistent with structure differences, but whether they are common is unknown (two songs).
- Any song beyond these two; the accept side of the margin is two songs.

## Decisions for Aaron

1. **Lead-in silence (Stairway, kappa 0.24 to 0.56 once trimmed).** Add a silence-aware start (trim both sides to a margin before the first audible event) to `follow_tab`? Recommend yes; it fixes a real artefact without touching a threshold. Not done here.
2. **Doubled bass/guitar notes.** Drop the detector's pitchless gems inside the span the tab covers, or keep both? Recommend dropping them in covered spans (the tab decides which notes are emitted there), and a pitch-to-lane mapper as its own task so the notes get lanes.
3. **Thresholds.** Keep 0.30 / 0.30 / 0.05 as dev-tuned. The part margin is thin (0.07 kappa between the lowest accepted part and the highest refused rated part; the null margin alone does not refuse the Guitar-2-as-bass decoy). Recommend no change until a third accepted song exists.
4. **Single-part tab files** (Gallows Pole bass 0.257 alone vs 0.807 joint): tell users to give all parts of a file together; or accept the risk.
5. **Drum section coverage uses the detector's lanes when present**, so Gallows Pole drums read coverage 0.0 (detector lane agreement 0.20) while their audio kappa is 0.363. Fine as a conservative signal, but it means no section of that part is ever treated as covered and no detector drum events are dropped. Keep?

## Checks run

`pytest tests/unit -q -p no:cacheprovider`: 1434 passed, 3 skipped, 1 deselected. `ruff check .` (engine/): clean.

## Boss notes (2026-12-06), also carried into R13 limitations
1. Interval agreement (Aaron's main measure for tabs) is NOT yet measured: detectors give pitchless fret gems. It needs a pitched source (basic-pitch or a stem-level pitch tracker) and is a CP2 item.
2. The part-level accept/refuse gap is thin: 0.008 in excess, 0.07 in kappa. Single-part tab files are the risky case. Re-confirm on more songs before any default ships.
3. By-ear list for Aaron (optional): Gallows Pole 227-306 s tail and its late drum entry.
