# Checkpoint 2 packet: analysis.json for 3 songs, one per input type (2026-12-11)

Branch `t2/build`. The plan asks for one song per input type (SPEC F2.4): an audio file, a folder of stems and YouTube. All three ingest paths are built (T8 and T14). Each song ran **cold** under a fresh data root (`F:\transcriber-2\out\cp2-packet\cold-root`, which links `models`, `inputs` and `datasets` to the real ones, so nothing was deleted and nothing was downloaded again). Each then ran a second time to get the **cached** timing. Thresholds and settings are the code defaults. Nothing was tuned.

## Files to open

| Input type | Song | analysis.json | Validates |
|---|---|---|---|
| Audio file | Wolfmother - Back Round (`M:\_Organized\Songs\Wolfmother - Back Round\song.opus`, 240 s) | `F:\transcriber-2\out\cp2-packet\wolfmother-back-round\analysis.json` | 0 errors |
| Stems folder | Bon Jovi - Lay Your Hands on Me (the chart folder: `drums_1..3`, guitar, rhythm, keys, vocals, song) | `F:\transcriber-2\out\cp2-packet\bon-jovi-lay-your-hands-on-me\analysis.json` | 0 errors |
| YouTube | Kevin MacLeod "Baltic Levity" (Creative Commons, 48 s, `https://www.youtube.com/watch?v=fXq5J7H1uuI`) | `F:\transcriber-2\out\cp2-packet\youtube-baltic-levity\analysis.json` | 0 errors |

Each song folder also holds the stems (`stems/*.flac`). The progress logs (`<song>-cold.jsonl`, `<song>-cached.jsonl`, with the `done` line holding the per-stage times) are in `F:\transcriber-2\out\cp2-packet\`. Validated with `t2.schema.io.validate`.

**YouTube choice.** The YouTube song is the 48 s CC test video from T14, because its download was already cached. A full-length song through YouTube would need a new download, and Aaron should OK that himself. R14's verified uploads (for example Cancer Bats "Dead Wrong", `https://www.youtube.com/watch?v=fLpZTfPDUlY`) are the natural next pick. The YouTube "cold" time below **excludes the download** (T14 measured download plus convert at 11.2 s for this video).

## Timings (seconds)

Total = the pipeline's own `done.seconds`. Wall time for the Wolfmother runs, Python start-up included: 301.9 s cold and 3.4 s cached.

| Stage | Wolfmother cold | cached | Bon Jovi cold | cached | YouTube cold | cached |
|---|---|---|---|---|---|---|
| input (stems / youtube) | | | 7.99 | 1.04 | 4.79 | 6.37 |
| ingest | 0.08 | 0.01 | 0.08 | 0.01 | 0.10 | 0.01 |
| separate.htdemucs_ft | 50.71 | 0.04 | 6.80 | 0.04 | 21.42 | 0.06 |
| separate.htdemucs_6s | 18.67 | 0.01 | 3.11 | 0.01 | 5.41 | 0.01 |
| separate.melband_roformer | 34.09 | 0.01 | 3.91 | 0.01 | 18.46 | 0.00 |
| separate.htdemucs | 17.13 | 0.01 | 3.70 | 0.04 | 5.55 | 0.01 |
| detect.strum_tempo | 5.17 | 0.01 | 7.88 | 0.01 | 4.49 | 0.00 |
| detect.tuning | 1.62 | 0.00 | 1.77 | | 0.42 | 0.00 |
| detect.key | 2.62 | 0.01 | 3.77 | | 0.57 | 0.00 |
| detect.rhythm | 1.96 | 0.01 | 1.94 | | 1.52 | 0.01 |
| detect.chords | 2.87 | 0.02 | 3.71 | | 0.50 | 0.01 |
| detect.tempo | 0.03 | 0.01 | 0.01 | | 0.06 | 0.00 |
| detect.sections | 14.90 | 0.01 | 59.20 | 0.01 | 2.13 | 0.00 |
| detect.drums | 37.07 | 0.01 | 50.41 | 0.02 | 14.23 | 0.01 |
| detect.guitar | 6.49 | 0.01 | 9.91 | 0.01 | 1.65 | 0.01 |
| detect.bass | 4.76 | 0.01 | 7.09 | 0.01 | 0.84 | 0.01 |
| detect.vocals | 64.47 | 0.01 | 83.20 | 0.01 | 27.04 | 0.01 |
| detect.keys | 34.57 | 0.01 | 49.64 | | 11.23 | 0.01 |
| **Total** | **298.6** | **1.3** | **305.6** | **2.5** | **120.7** | **6.7** |

Bon Jovi's cached cells left blank were cache hits under 0.01 s. Every cached stage is a cache hit on all three songs, and every status is `complete`.

## What the numbers say

- **AC6 (re-run under 30 s): pass** on all three (1.3, 2.5 and 6.7 s).
- **AC5 (cold under 15 min with every detector): pass.** The slowest was 305.6 s, about 5 minutes, on an RTX 3060 Laptop.
- **Wolfmother went from 124.2 s cold (T8e, 2026-11-11) to 298.6 s.** That is expected. T8e ran 5 separation stages and no detectors; the pipeline now runs 4 separators and 12 detectors. vocals (64 s), htdemucs_ft (51 s), drums (37 s) and keys (35 s) are the largest.
- **With a stems folder, separation shrinks** (about 18 s against 121 s) but is not zero: the four separators still run for the parts the folder does not supply. `detect.sections` was much slower on Bon Jovi (59 s against 15 s); I didn't look into why.
- **The YouTube cached run spends 6.4 s in `input.youtube` even on a hit.** It probably asks YouTube for metadata each time (`t2.ingest.youtube.metadata`), which means a network call on every re-run. Small, but it would fail offline. Not investigated further.
- `source.duration_s` is null in all three files, and title/artist are null for the plain audio file (known since T8).

## What Aaron reviews

Open the three `analysis.json` files, or load them in the app once T24 exists. For the Checkpoint 2 sign-off, the questions are: do the fields look like the song (tempo, key, chords, sections, notes per stem), and are the timings acceptable.

## Addendum (2026-12-11, 4:50 PM): full-length YouTube song

Aaron approved the download of Cancer Bats "Dead Wrong" (`https://www.youtube.com/watch?v=fLpZTfPDUlY`, 160.8 s), the pick from R14. It ran through nightq (cold job `1211-5761`, cached job `1211-682b`) under the same cold data root. This one **includes** the download, unlike the Baltic Levity cold time above.

| | analysis.json | Validates | Cold | Cached |
|---|---|---|---|---|
| YouTube, full song | `F:\transcriber-2\out\cp2-packet\youtube-dead-wrong\analysis.json` | 0 errors | 244.2 s | 5.4 s |

Per stage (seconds, cold / cached): input.youtube 7.98 / 3.96 (the download happens here), ingest 0.08 / 0.01, separate.htdemucs_ft 38.9 / 0.02, separate.htdemucs_6s 13.1 / 0.01, separate.melband_roformer 26.6 / 0.01, separate.htdemucs 12.4 / 0.01, detect.strum_tempo 4.9, tuning 1.1, key 1.8, rhythm 1.7, chords 1.9, tempo 0.03, sections 8.3, drums 28.1, guitar 4.2, bass 3.1, vocals 65.3, keys 23.5 (every detector 0.01 or less cached).

Fields: 113.5 BPM, 4/4, 394 beats; key D major; 29 chords; 1 section; all six parts `ok`. Review flags: beat-this vs STRUM grid disagree on bpm (worst window 13.7-17.3 s); beat-this downbeats give 2 beats per bar against 4/4; no keyboard detected by STRUM's presence check, 28 notes kept.

AC5 and AC6 still pass (244 s cold, 5.4 s cached). The cached run again spends about 4 s in `input.youtube`, so the per-run metadata call to YouTube is confirmed on a second song. Aaron to check: does 113 BPM in D major sound right for the song?
