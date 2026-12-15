# Checkpoint 3 packet (2026-12-14)

Report: `docs/reports/m3-outputs.md`. Short version: three draft songs are ready and pass the file checks.
Nothing has been played in the game. The locked chart run has not happened.

Answer Q1 and Q2 in one message (e.g. `Q1 yes, Q2 a`), then do the checks as you have time.

## Q1. Download CHOpt, or skip it?

CHOpt checks that star power paths are valid (half of AC13). It is not installed.

- **What would be downloaded** (from `tasks/findings/T20a.md`, section 11): the CHOpt command-line release from
  its GitHub releases page, a few MB, into `C:\Users\aaron\Services\chopt`, used only to check star power paths.
  No repo file names a version or a link.
- **yes:** a worker downloads it, checks `CHOpt --help` and does a dev-set run with the real program (the bench
  now takes `--chopt PATH`, but its command flags have only been tested against a fake), and only then queues
  the locked run with `--chopt`. A "found" result means CHOpt exited 0; the path itself is not inspected.
- **skip:** the locked run is queued as is. AC13 stays "scan-chart part measured; CHOpt part not measured".

The locked run (T20c) runs once. It was estimated at about 150 minutes of GPU time (`reports/t20b.md`).
**Recommendation: yes.** It is small, and after the locked run it cannot be added to that run's report.

## Q2. SPEC 10.9: keep STRUM's lane model, or try a replacement?

For keeping it:
- Onsets are good: the CP2 locked run passes STRUM's published figure on drums, guitar and bass (guitar and bass are not an untouched holdout: the 8 ms latency was chosen on that set).
- Drum lanes are reasonable (lane F1 0.751 release, 0.761 summed, same run).
- Charters do not agree on guitar and bass lanes either: two-stage agreement 0.563 guitar, 0.489 bass, both
  under the 0.60 bar, so R31 stage 0 said STOP (`F:\transcriber-2\out\r31\stage0\result.md`). You dropped R31
  on 2026-12-14.

For replacing it:
- Guitar and bass lanes are close to random. Lift over a shuffled-lane null: guitar 0.046 release, 0.088 summed;
  bass -0.046 and -0.014. Two charters get 0.237 and 0.279; a model given the exact pitch got 0.174 and 0.283.
- The direction of the next note matches the chart 0.374 / 0.389 on guitar (chance about 0.35; charters 0.770)
  and 0.684 / 0.672 on bass (chance 0.62 / 0.59; charters 0.839).
- Wrong lanes count as errors for the review flags. Guitar and bass have error rates of 0.73 and 0.89 per 2-bar
  window, too high for AC16's lift of 1.5 to be possible.
- STRUM has had no commits since 2026-05-10 (SPEC 10.9).

The charter and exact-pitch figures come from R31's train/val songs, the STRUM figures from the locked songs, so
the gaps are indicative, not paired.

Options:
- **a)** Keep STRUM for now. Decide again after the playtest and T20e. If re-laning is what costs you time, do
  only the small CPU rank mapper (R31 stage 1), judged on direction, not on exact lanes.
- **b)** Build that rank mapper now.
- **c)** Try a new model (for example the MuScriptor head). New design work and GPU time; gain unknown.

**Recommendation: a.** The weakness is real, but the measured target (exact lanes) is one charters do not agree
on, and nothing yet shows how much the wrong lanes cost when you finish a draft.

## 3. Check flags in Moonscraper

Open `notes.mid` in `F:\transcriber-2\out\t21-review-events\Aerosmith - Love in an Elevator (T2 review events)\`.

1. Do you see text events that start with `t2review` (for example `t2review drums density_outlier`)?
2. Drum flags are listed at 0:00-0:09, 0:10-0:19 and 5:32-5:44 (`review.json`). Do the events sit there?

If yes, those events get turned on by default. scan-chart counts are the same with and without them.
Still open from Checkpoint 2.5: the five Moonscraper spot checks (`tasks/cp2.5-packet.md`, section 3).

## 4. Playtest the 3 drafts in Clone Hero (AC8)

Copy these folders from `F:\transcriber-2\drafts\` into a folder Clone Hero scans (the suite spec's test
library is `M:\_Organized\Test`), then rescan:

- `C&O - Wings of Infinity (T2 draft)`
- `Eagles - Life In The Fast Lane (T2 draft)`
- `Aerosmith - Love in an Elevator (T2 draft)`

Check list (from T17e), per song:
1. It appears in the library and loads.
2. Guitar, bass, drums, keys and vocals are there. Audio: drums, bass, guitar, vocals and the backing track.
   There is **no** separate keys audio.
3. Difficulty display: `song.ini` has no `diff_*` values. Note what it shows.
4. HOPOs (`hopo_frequency = 161`) feel right on guitar and bass.
5. Sustains end where they should; star power is where the chart says.
6. Drum fills and star power phrases line up and do not clash.
7. Album art: none in these drafts.
8. Sections: are they sensible places to practise?

Also: play one Easy or Medium part. Some lower difficulties have star power phrases with no notes in them.
Drums and guitar first. Note sync, missing notes, wrong lanes and anything unplayable.

## 5. Later: two trials (both need your time, neither is built)

| Trial | What you do | Exists now | Missing |
|---|---|---|---|
| T20d, blind paired playtest (AC14) | 10-15 songs: play ours and the community chart with labels hidden, plus one lower difficulty on 3 songs and 2-3 damaged charts; rate each on five items, 1-5 | the rubric (`SPEC-chart-gate.md` section 4) | the hidden pairs, the random order, the rating sheet, drafts of the locked-set songs (needs GPU) |
| T20e, draft usefulness (AC15), about 2-4 h | 1 warm-up and 2 pairs: finish one song from our draft and chart the other from scratch (drums pair, then guitar), 60-90 s each, with a stopwatch; rate them blind a week later | `t2 chart diff`, the rubric | the song pairs, their drafts, the stopwatch sheet |

Do not pick C&O, Eagles or Aerosmith for T20e: you will already have seen their drafts.
No code for either trial has been started.
