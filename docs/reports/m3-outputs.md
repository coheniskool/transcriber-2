# M3 report: outputs (T21)

Date: 2026-12-14. Branch `t2/build` (f153f52). Checkpoint 3 packet: `tasks/cp3-packet.md`.

**The M3 locked chart run (T20c) has not been run.** Every chart-accuracy number below from the rehearsal is a
**dev** number. It is not the M3 result.

| AC | Status |
|---|---|
| AC8 loads and plays in Clone Hero | not measured |
| AC9 accuracy on 10+ songs, against STRUM | M3 (generated charts, locked): not measured. Dev rehearsal and the CP2 detector run below |
| AC10 piano on stem at least as good as v1 on mix | M1 numbers: met on real audio, not on synthetic |
| AC13 scan-chart and CHOpt | scan-chart: 0 errors. CHOpt: not measured |
| AC14 blind paired playtest | not measured |
| AC15 draft usefulness | not measured |
| AC16 review flags | measured: drums on, guitar and bass experimental |

# Part A: verified

## A1. Draft song folders

In `F:\transcriber-2\drafts`, built with the `finish_song` path of `t2 export --chart` (all 4 difficulties,
gameplay, `review.json`, lint), on CPU, from the T20b rehearsal's cached analysis runs. The function was called
from a small script to set the title and artist: the command has no flag for them, and these runs carry none, so
it would have titled each song `mix`.

| Folder | Scan errors / warnings / info | Rule errors / warnings / info | Dev F1 at +-50 ms, drums / guitar / bass |
|---|---|---|---|
| C&O - Wings of Infinity (T2 draft) | 0 / 7 / 9 | 0 / 93 / 3486 | 0.940 / 0.844 / 0.819 |
| Eagles - Life In The Fast Lane (T2 draft) | 0 / 8 / 9 | 0 / 157 / 2866 | 0.907 / 0.689 / 0.785 |
| Aerosmith - Love in an Elevator (T2 draft) | 0 / 10 / 9 | 0 / 311 / 4110 | 0.830 / 0.700 / 0.696 |

Scan and rule counts: each `<folder>.build.json` (`t2 lint`). F1: rehearsal `report.md` table T3, column
F1@indep. It scores the rehearsal's Expert chart, built from the same `analysis.json`, not the draft file.

**How picked:** dev songs only (none is named in an R13 locked manifest); drums, guitar, bass and vocals in the
reference; audio match `pass`; artist not in STRUM's training lists (`strum-holdout` or `unknown`); no offset
flag; the three smallest offset window spreads among those (1.3, 2.4, 3.2 ms). Scores were not used.
Blink-182 (the one shared dev song with a reference keys part) was passed over: in STRUM's training data and
flagged `pm25_sensitive`.

**What these drafts are not:**
- The input audio is the sum of the community chart's own stems, separated again. It is easier than a YouTube
  upload (the rehearsal's `summed` arm).
- They are dev songs, and the review-flag model was fitted on dev songs, so their flags are not held out.
- No `keys.ogg` (the separated keys stem also holds the guitar), though `notes.mid` has a keys part. No album art.

**Scan warnings** (scan-chart): `emptyStarPower` 6 / 8 / 10, `missingValue` 8, `noAlbumArt` 1, and on C&O one
`difficultyNotReduced`. Lint also reports empty star power phrases (`pub.sp.all.not_empty`) on some Easy,
Medium or Hard parts. The rehearsal built Expert only, so it never saw these.

## A2. Folder scan (T21 done-when)

```python
sys.path.insert(0, r"C:\Users\aaron\Claude and Projects\backstage-hero")   # main, e6f9629
chart_rename.scan_and_fix_chart_library(r"F:\transcriber-2\drafts", dry_run=True)
```

Result: `{'confirmed_ok': 3}`, 0 need review, 0 skipped. md5 of all 30 files under the drafts folder was
identical before and after.

## A3. AC9 evidence: dev rehearsal (not the M3 result)

`F:\transcriber-2\out\t20b-rehearsal\report\report.md`, table T1. Dev set, summed arm, commit 3df08f1371,
chart source, onset F1, independent offset, bootstrap 95 % interval.

| Instrument | Songs | F1 +-50 | F1 +-25 | F1 +-100 | Lane F1 +-50 | Style distance | Writer delta F1 |
|---|---|---|---|---|---|---|---|
| drums | 10 | 0.855 [0.812, 0.895] | 0.838 [0.790, 0.883] | 0.888 [0.865, 0.912] | 0.742 [0.687, 0.800] | 0.069 [0.049, 0.088] | 0.001 [-0.008, 0.010] |
| guitar | 10 | 0.665 [0.616, 0.718] | 0.641 [0.592, 0.699] | 0.684 [0.633, 0.738] | 0.320 [0.261, 0.375] | 0.168 [0.129, 0.209] | -0.004 [-0.008, -0.000] |
| bass | 10 | 0.761 [0.721, 0.800] | 0.748 [0.703, 0.790] | 0.771 [0.732, 0.808] | 0.142 [0.097, 0.192] | 0.138 [0.118, 0.161] | 0.000 [-0.005, 0.008] |
| keys | 2 | 0.278 (n<8) | 0.273 | 0.324 | 0.082 | 0.321 | -0.039 |
| vocals | 10 | 0.350 [0.300, 0.396] | 0.208 [0.167, 0.247] | 0.563 [0.501, 0.621] | - | - | 0.002 [-0.008, 0.011] |

- STRUM comparison (table T2): **blocked, n<8** for every instrument (5 songs outside STRUM's training lists).
  No pass or shortfall is claimed from the rehearsal.
- No real-release songs and no out-of-envelope songs in the rehearsal.
- All T9 controls passed; 0 failed songs.

## A4. CP2 detector run on the locked sets (verified, but not an M3 chart run)

`F:\transcriber-2\out\r15b\report\report.md`, run `cp2-r15-charts-locked-2`, commit 811250713c. It scores the
detector's `analysis.json` events **before the M3 chart writer existed**. Guitar and bass are not an untouched
holdout: the 8 ms latency was chosen from the first run's locked-set errors.

| Instrument | Arm | Songs | F1 +-50, independent offset | STRUM method (+-100, searched), pooled | STRUM published |
|---|---|---|---|---|---|
| drums | release | 12 | 0.868 [0.844, 0.891] | 0.885 [0.863, 0.908] | 0.838 |
| drums | summed | 25 | 0.853 [0.833, 0.872] | 0.878 [0.863, 0.894] | 0.838 |
| guitar | release | 8 | 0.708 [0.676, 0.741] | 0.745 [0.698, 0.787] | 0.651 |
| guitar | summed | 18 | 0.650 [0.569, 0.712] | 0.684 [0.603, 0.744] | 0.651 |
| bass | release | 10 | 0.735 [0.618, 0.827] | 0.797 [0.705, 0.859] | 0.694 |
| bass | summed | 22 | 0.767 [0.705, 0.817] | 0.809 [0.764, 0.847] | 0.694 |

Under that run's decision rule (STRUM's figure at or below the upper end of our interval), per song, each song
once: drums 0.880 [0.864, 0.895] (n=25), guitar 0.694 [0.620, 0.746] (n=18), bass 0.812 [0.767, 0.849] (n=22)
all pass. Leakage is screened by artist name, not proven. Vocals and keys were not in that run.

## A5. Ceiling

Agreement between two professional charts of one song, onset F1 at +-50 ms (`tasks/findings/S5.md`).

| Instrument | Songs | Ceiling | Copies excluded |
|---|---|---|---|
| drums | 10 | 0.71 [0.54, 0.86] | 0.63 [0.47, 0.80] (8 songs) |
| guitar | 9 | 0.74 [0.57, 0.89], blocked (AC-S9 asks 10) | 0.67 (7 songs) |
| bass | 12 | 0.76 [0.58, 0.91] | 0.71 [0.51, 0.88] (10 songs) |
| keys | 0 | blocked | - |

It is a fragile figure (S5 section 0): official versions dominate, no two independent community charters are
in it, and chart offsets do not always transfer. Our drum F1 sits above it; that is not evidence of being
better than a charter.

## A6. AC10: piano

From M1 (`docs/reports/m1-stems.md`), separator `htdemucs other` against the full mix:

- MAESTRO pianos in real band backings (150 excerpts, T7b), median exact-pitch onset F1 gain: +0.124, +0.134,
  +0.065 at 0, -6, -12 dB.
- 40 real Clone Hero songs: +0.013 exact (p=0.0002), +0.050 pitch class (p=0.0001). Weak truth (pro-keys charts).
- 16 synthetic Slakh songs: **worse**, median 0.350 against 0.385 for the mix (p=0.19).

`t2 piano`'s output (T16) was compared with v1's score writer on one song, not scored against a truth. AC10 was
not re-measured on M3 output.

## A7. AC13: scan-chart

- Drafts: 0 errors (table A1).
- Rehearsal charts (report table T10): 0 errors, 0 warnings on drums 10, guitar 10, bass 10, keys 2, vocals 10
  charts. Expert only. Star power written in 10/10 (keys 2/2).
- CHOpt: see B.

## A8. AC16: review flags (`tasks/findings/T18b.md`)

Dev sets, leave one song out. Ships `on` if lift >= 1.5 and the lower 95 % bound is above 1.

| Part | Status | Songs | Base error rate | Lift [95 %] | Share of errors caught (capture) |
|---|---|---|---|---|---|
| drums | on | 22 | 0.366 | 1.851 [1.545, 2.314] | 0.043 |
| guitar | experimental | 21 | 0.732 | 1.34 [1.26, 1.412] | 0.053 |
| bass | experimental | 17 | 0.889 | 1.125 [1.091, 1.166] | 0.022 |

Lift is at most 1 / base error rate, so guitar (base 0.73) is capped at 1.37 and bass (base 0.89) at 1.12.
**AC16's 1.5 is unreachable for them** at these error rates, whatever the flag model. Drum flags are precise
but catch few errors (4 %). Keys and vocals have no model.

## A9. Locked-run log

`F:\transcriber-2\bench\locked-runs.jsonl`, 3 lines:

| Run | UTC | Commit | Prior runs on that set |
|---|---|---|---|
| cp2-r15-charts-locked-1 | 2026-12-11T05:48 | d08f548c82 | 0 |
| cp2-r22-tempo-locked-1 | 2026-12-11T22:14 | 5e21c0ec94 | 0 |
| cp2-r15-charts-locked-2 | 2026-12-14T06:05 | 811250713c | 1 (approved rerun) |

`cp3-t20c-charts-locked-1` is **not** in the log: not run. The S7d reducer comparison also used its locked set
once (nightq 1214-4b26, `tasks/findings/S7d.md`). T21 opened no locked chart.

## A10. Provenance

| Item | Value |
|---|---|
| Rehearsal report.json sha256 (LF line ends, as `report-sha256.txt`) | 18ecb28b5419700de129053caaa8b41a1a28992f1738c24474bcacb90f2846d3 |
| Rehearsal dev manifest | a3b698d83ffaf5d12ef1011438aa0055c74c7b54985beaf0fdbd07b3e6a9ed6f |
| R15b report.json sha256 (LF) | fe80eef22cab8b557bc269fc9ca163ef7b0a8aff555eb7a6f260a4fef2a8b338 |
| ceiling.json sha256 | 50b0773d26a0735a15efaf402e9002f2fa12c5226f7d759e43c49c2c961338a4 |
| priors.json sha256 | 65b364de260fd4aab095099b9810da7ad5a4d0193f803b1a9fbc44618e90cf87 |
| Draft review model sha256 | fccc9ea7e725fda799ee31bb23768720e6094ba720b8dc1a0e1ef784214b5971 |
| Draft code | f153f52, `engine/`; scan tools from the main checkout `tools/scan` |
| Draft analysis.json sha256 (match the rehearsal's) | C&O 2a18d58c..., Eagles 8f05afdf..., Aerosmith b1a98372... |
| Separators in those runs | drums, bass `htdemucs_ft`; guitar `htdemucs_6s`; keys `htdemucs other`; vocals `melband_roformer` |
| Draft notes.mid sha256 (first 16) | C&O 69a45a349554240a, Eagles 3ee07b54fc36b5fb, Aerosmith 9cecb6bc0164e9e3 |

## A11. Playtest notes

None yet: Aaron has not played a generated chart in Clone Hero. Things already known from the files: no
`keys.ogg`, no album art, no `diff_*` values in `song.ini`, empty star power phrases on some lower difficulties.

# Part B: not yet measured

| What | Why not | Needs |
|---|---|---|
| AC8: load and play in Clone Hero | only Aaron can | the 3 drafts |
| AC9 on M3 charts, locked set (T20c) | waits on Q1 (CHOpt) | Aaron's answer, then a GPU queue run |
| AC13 CHOpt half; T17f's CHOpt check | CHOpt not installed | Q1, then a dev-set check of the flags (below) |
| AC14 blind paired playtest (T20d) | not built | Aaron's time |
| AC15 draft usefulness (T20e) | not built | Aaron's time |
| Lower difficulties in game; drum fills against star power | only in game | playtest |
| Flags visible in Moonscraper | only Aaron can | `tasks/cp3-packet.md` step 3 |
| HOPO, sustain and star power feel | only in game | playtest |
| Real-release and out-of-envelope arms on generated charts | rehearsal had neither | T20c |
| Vocals and keys accuracy, locked | keys dev had 2 songs; no locked run | T20c (keys may stay blocked) |

Before T20c: the bench takes `--chopt PATH` (default `T2_CHOPT`; added 2026-12-14, merge 4ff3237), tested only
with a fake program. The CHOpt flags and "exit 0 means a path was found" are unverified against a real CHOpt, so
a dev-set run with it comes before the one locked run.
