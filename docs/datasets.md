# Datasets for evaluating and fine-tuning

Researched 2026-11-08. Personal use only (SPEC §1): nothing below gets redistributed, and no audio is committed.

## Summary

The best source of well-reviewed, real-recording charts is **already on this PC**: Aaron's Clone Hero library on `M:\_Organized`. Many of its songs ship with per-instrument stem audio (`drums.ogg`, `guitar.ogg`, …), which makes them real-music multitracks with human-authored note timing. That is the same kind of data STRUM trained on.

## 1. Chart + audio sources (rhythm-game charts)

| Source | What it is | Quality signal | Access | Size / count (2026-11-08) |
|---|---|---|---|---|
| **Local CH library** `M:\_Organized` | Aaron's downloaded charts: official-game conversions and customs | Mixed; official ones are professionally authored. Known bad folders: `[dupN]`, `_Organized_needs_review` | Already local, read-only | ~7,978 `song.ini`, ~5,398 `notes.mid`, ~13,624 `drums*.ogg`/`guitar.ogg` stem files (`find` counts at depth 4; the `.chart` count was not taken) |
| **Chorus Encore** (enchor.us) | The main CH chart index | Every *charter* passes a review before being listed (per a 2026 community blog; RhythmVerse has no such gate) | Search at `https://api.enchor.us/search` (schema per the open-source Bridge client, `Geomitron/Bridge`); Bridge itself can queue bulk downloads | Large; not counted |
| **C3 / Rhythm Gaming World DB** | Rock Band customs (C3 brand + GHtoRB3) | C3 releases are authored to C3 rules (STRUM's `c3_rules.py` enforces them); older community tracks carry gold/silver/bronze tiers. The community DB itself has no quality gate | Downloads via the RGW database and Nautilus/Onyx tools; RB format needs conversion | ~650 C3 songs in STRUM's pool |
| **RhythmVerse** | RB/CH customs index | No review process | Web | Large |
| **`3podi/audio2chart-charts`** (HF dataset) | Charts used to train audio2chart | Unknown | `huggingface-cli download 3podi/audio2chart-charts charts.zip --repo-type dataset` | One `charts.zip`; charts only, apparently **no audio** |

What STRUM trained on (from `vendor/strum/paper/holdout_inventory.json` folder names):

| Origin | Songs |
|---|---|
| Guitar Hero | 822 |
| C3 customs | 647 |
| Rock Band | 448 |
| Fortnite Festival | 182 |
| Rock Band 4 | 150 |
| Custom | 134 |

That is official-game charts plus vetted customs. Those charts and audio are not public; STRUM's authors had their own copies, and much of the local library is the same kind of material.

**Caveats:**
- Some local folders hold a chart for a *different song* (vault `project_clonehero_chart_pipeline`); every chart needs the audio-match check from plan T20 (f4).
- Official-game charts on Expert are dense and human-simplified. They measure "what a charter would write", not pure transcription accuracy.
- Chart timing has sync conventions; score with global offset search (STRUM's method).

## 2. Music-transcription datasets (audio + aligned MIDI)

| Dataset | Instruments | Real or synthetic | Licence | Size | Use in 2.0 |
|---|---|---|---|---|---|
| **Slakh2100-redux** (Zenodo 4599666) | All, incl. piano, guitar, bass, drums | Synthetic | CC BY 4.0 | ~100 GB full; avoid the `omitted/` folder | M1 separation + piano-on-stem |
| **E-GMD** (Magenta) | Drums | Real drum kits (43), MIDI-triggered | CC BY 4.0 | 444 h; ~90 GB audio+MIDI, 103 MB MIDI only | Drum transcription eval / fine-tune |
| **GuitarSet** | Acoustic guitar | Real | MIT (per mirdata) | 360 excerpts, small | Guitar note-detection sanity |
| **IDMT-SMT-Bass** | Bass | Real | Check | Small | Bass sanity |
| **MAESTRO**, **ASAP** | Solo piano | Real | CC BY-NC-SA / per-piece | Already on `F:\` | v1 piano baselines |
| **DadaGP** | Guitar Pro scores (no audio) | Symbolic | Access on request, research only | 26,181 songs | Fret-mapping / tab priors only; skip unless needed |
| **MUSDB18-HQ** | vocals/drums/bass/other | Real | Research/non-commercial | ~30 GB | Separation SDR on real songs |

## 3. Recommendation

1. **Evaluate and fine-tune primarily on the local library.** Index it once (T4-bis below), keep songs with separate stems and a `notes.mid` that passes the audio-match check, and split by artist so test songs never share an artist with training songs.
2. **Use the stem audio in the library as real multitracks.** It gives M1 a *real-recording* separation benchmark (mixed stems vs separated) next to Slakh, which addresses v1's "never calibrate on synthetic audio" rule better than Tier C alone.
3. **Top up from Chorus Encore** only for gaps (genres, instruments), via its search API and charters' review status. Ask before any bulk download over 10 GB.
4. **Add E-GMD** if drum fine-tuning is attempted (CC BY 4.0, real kits). Download the MIDI-only archive first and ask before the 90 GB audio.
5. **Skip** RhythmVerse (no review), DadaGP (access request, symbolic only) and `audio2chart-charts` (no audio) unless a specific gap needs them.
