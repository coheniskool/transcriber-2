# SPEC: Real-piano stems test (T7b)

Version 1 · 2026-11-10 · Status: **draft, awaiting Aaron's confirmation**
Position: **after Checkpoint 1, before T8** (Stage 1 follow-up to M1). Follows `docs/reports/m1-stems.md` and ADR-007's open item.
Does not replace `SPEC.md`; it adds one benchmark.

## 1. Objective

**Question:** on real recorded piano mixed with a real band, does separating the audio first (`htdemucs other`, `6s piano`, etc.) improve piano transcription over feeding the mix?

Why: M1 could not answer this. Slakh pianos are synthesised, and CH "keys" charts are a simplified, octave-shifted truth. ADR-007's piano row is provisional until this runs.

How, in one line: take real MAESTRO piano (true MIDI truth), mix it with backing stems from real CH songs at controlled levels, then score ByteDance transcription of the mix versus each separated stem versus the clean piano (the oracle).

Users: Aaron (decides ADR-007's piano row), and the T10+ engine design.

### Acceptance criteria

- **A1.** A reproducible set of 150 MAESTRO test-split excerpts, each mixed at 3 piano levels (450 mixes), built from a fixed seed and described in a committed manifest.
- **A2.** For each mix, onset F1 (exact pitch, 50 ms) for 7 inputs: mix, `htdemucs other`, `htdemucs_ft other`, `6s piano`, `6s piano+other`, oracle (clean MAESTRO audio), and the backing-only control.
- **A3.** A report that states, per piano level, the median change in onset F1 versus the mix for each stem input, with paired Wilcoxon p-values and better/worse counts.
- **A4.** The decision rule in section 7 is applied exactly as written, and its result is stated first in the report.
- **A5.** Verified and unverified results are in separate sections; any check that cannot be measured is reported as blocked, not passed.
- **A6.** Everything resumes from cache: a rerun makes no GPU calls for finished work.
- **A7.** A validity cross-check (section 4a): the synthetic-mix result is compared with the same comparison on real mixed CH songs that have a keys stem, and the report says whether they agree.

## 2. Commands

```
cd engine   # with T2_DATA=F:\transcriber-2
uv run t2 bench piano-mix --pieces 150 --levels 0 -6 -12 --seed 20261110 --tag m1b          # build + run, resumable
uv run t2 bench piano-mix --tag m1b --rescore                                               # rescore from cached MIDI (CPU)
uv run t2 bench piano-mix --tag m1b --report-only                                           # write the report from cached scores
uv run pytest -q ; uv run ruff check . ; uv run ruff format --check .
```

Outputs (not in git) under `F:\transcriber-2\out\bench\piano-mix\`: `manifest-m1b.json`, `mixes/` (FLAC), `transcriptions/`, `scores/`, `results-m1b.{json,md}`, `sanity-m1b.json`, logs. The findings go in `tasks/findings/T7b.md`; the report and ADR-007 update are in section 8.

Estimated cost (not measured): about 60 s of GPU per (excerpt, level) pair, so about 7 to 8 h for 450 pairs; disk under 20 GB. The run is background and resumable, one GPU job at a time under `gpu.lock`.

## 3. Project structure

```
engine/t2/data/maestro.py          # MAESTRO v3 index: split, MIDI->notes, audio path, excerpt slicing
engine/t2/data/backing.py          # pick CH songs with no keys stem; sum non-piano stems; excerpt
engine/t2/bench/piano_mix.py       # the bench: manifest, mixing, run, score, report (reuses piano_stem scoring)
engine/tests/unit/test_data_maestro.py
engine/tests/unit/test_data_backing.py
engine/tests/unit/test_bench_piano_mix.py
docs/reports/m1-stems.md           # addendum after the run
docs/adr/007-separation-per-stem.md  # piano row updated only with Aaron's OK
```

Data used (read-only): `F:\maestro\maestro-v3.0.0` (MAESTRO v3.0.0; 287 pieces have audio on disk, 177 of them test split, 20 h), CH library own stems and `ch-index.parquet`, the existing stem and transcription caches under `F:\transcriber-2\`.

## 4. Design

**Piano material.** Test-split pieces only. ByteDance's piano model was trained on MAESTRO, so train and validation pieces would inflate every input. 150 pieces drawn at random (seeded) from the 177 on disk, one 60 s excerpt each: start chosen at random between 10 s and (duration − 70 s); pieces shorter than 70 s are skipped; an excerpt needs at least 100 notes.

**Truth.** The MAESTRO MIDI notes, clipped and shifted to the excerpt. Pitch is exact: no octave alignment, no lag search beyond a check that the best lag is near 0 (MAESTRO's audio/MIDI alignment is a few ms).

**Backing.** A 60 s excerpt of a CH song's own stems, summed, **excluding any keys stem**. Only songs with separated stems and no keys stem are eligible, so the backing should contain no piano. Each song is used at most 8 times; the draw is seeded.

**Mixing.** `mix = piano + g · backing`, with gain `g` set so the piano's mean power relative to the backing is the level (+0, −6, −12 dB over the excerpt). The achieved ratio is measured and must be within 0.1 dB of the target. No clipping: mixes are written as 24-bit FLAC after scaling the whole mix to a peak of −1 dBFS (the same scale is applied to the oracle so levels stay comparable).

**Inputs scored** (all through the same ByteDance transcriber, batch size 1, as in T6):
1. `mix`
2. `htdemucs other`
3. `htdemucs_ft other` (the 4× slower model; included because CH never ran it)
4. `htdemucs_6s piano`
5. `htdemucs_6s piano+other`
6. `oracle`: the clean MAESTRO excerpt (upper bound, level-independent)
7. `backing only`: the backing alone (negative control; should find almost nothing)

**Metrics.** Onset F1 (exact pitch, 50 ms), precision, recall, onset+offset F1, notes out per note in truth (over-notation). Paired Wilcoxon per level against the mix.

## 4a. Validity cross-check (added after research, 2026-11-10)

A clean sum of separately recorded sources can flatter or hurt separation compared with a real band recorded together
(published synthetic-vs-real gaps exist; see section 12). To guard against that, the bench also runs the same inputs on the
CH songs that have a keys stem (36 in the separation bench), using the real mixed song:
- Input: the real CH mix; separated stems from the same models.
- Reference: ByteDance's transcription of the song's own clean keys stem ("oracle transcription"), the same pseudo-truth T6 already reports. It is not ground truth.
- Reported as an extra table. The decision rule in section 7 uses the MAESTRO result only; if the two disagree in
  direction, the report says so and does not claim "stems help" without qualification.

## 5. Code style

- Python 3.12, ruff-clean (`ruff check`, `ruff format`), type hints on public functions, small modules, the existing `t2.emit` JSON-line protocol for progress, info and done lines.
- Reuse, do not copy: the scorer and transcriber wrapper from `t2.bench.piano_stem`, the cache and `stem_file` from `t2.separate`.
- Every cached artefact is keyed by content (seed, piece id, start, level, song id) so changing a parameter cannot silently reuse stale files.
- One local commit per task on its own branch; no push.

## 6. Testing strategy

Unit (GPU-free, a fake separator and fake transcriber):
- The index yields only test-split pieces with audio on disk; train and validation are refused.
- Excerpt slicing: notes are clipped and shifted correctly; short pieces are skipped.
- Backing never includes a keys stem; reuse cap respected; seeded draw is reproducible.
- Mixer: achieved piano-to-backing ratio within 0.1 dB at each level; peak at −1 dBFS; no clipping.
- Bench end to end with fakes; resume skips finished work; rescore and report-only need no GPU.

Real-audio checks (the bench refuses to write a report if any fail; failures are reported, never weakened):
- **Oracle** on clean MAESTRO excerpts: median onset F1 in [0.85, 1.0] (published ByteDance figure is about 0.96 note F1 on MAESTRO).
- **Backing-only** control: median notes out per second below 10% of the oracle's.
- **Known shift:** the oracle with a 137 ms offset recovers the offset to ±2 ms.
- **Second implementation** of F1 agrees to 1e-3, as in T6.
- **Contamination check:** transcribing the backing alone must not produce piano-like output on more than 5% of excerpts; any backing that does is dropped and re-drawn.
- Run once on 10 excerpts first (smoke) and read per-piece numbers before the full run.

Report must include: the decision-rule result first, per-level tables, effect sizes with p-values, notes out per truth note, VRAM and runtime, verified vs not-verified sections.

## 7. Decision rule (fixed before the run)

Primary comparison: `htdemucs other` versus `mix`, median paired change in exact-pitch onset F1.

- **Stems help** if, at 2 or more of the 3 levels, the median change is ≥ +0.02 and the paired Wilcoxon p < 0.01 (better count above worse count).
- **Stems do not help** if no level reaches ≥ +0.02 with p < 0.01, or if the change is negative at 2 or more levels.
- **Mixed** otherwise; the report says exactly where it helps and where it does not.

Secondary (reported, not decision-bearing): `htdemucs_ft other`, `6s piano`, `6s piano+other`; and the gap to the oracle (how much of the ceiling each input recovers).

The rule is not changed after seeing results without Aaron's approval.

## 8. Deliverables and effect on the plan

- `docs/reports/m1-stems.md` gains an addendum with the A3/A4 result.
- ADR-007's piano row is updated only with Aaron's OK.
- If stems do not help here either, the piano front end is dropped from the design and the over-notation work moves to the transcriber and post-processing (M1 option 3 territory).

Plan entry to insert before T8:

```
#### T7b Real-piano stems test (SPEC-piano-testset.md)
- Needs: CP1 · Model: Opus 5.5 · Effort: high · Size: M (about 1 day, plus an 8 h unattended run)
- Build: engine/t2/data/{maestro,backing}.py, engine/t2/bench/piano_mix.py, tests, then run and write the addendum.
- Done when: the report states the decision-rule result on 150 test-split MAESTRO excerpts at 3 levels, with verified and unverified results separate.
- Verify: unit tests green, all real-audio checks pass, smoke run read before the full run.
```

## 9. Boundaries

**Always**
- Use MAESTRO test-split pieces only; record the manifest and seed.
- Check for existing work (branches, `F:\` caches) before building.
- Run the real pipeline end to end before claiming a stage works; cross-check surprising numbers with a second tool.
- Keep finished work in cache; report verified and hoped-for results separately.

**Ask first**
- Changing the decision rule, the levels, the piece count or the excerpt length after seeing any result.
- Using non-MAESTRO piano, or backing that includes a keys stem.
- Downloading data, or using more than 50 GB of disk.
- Updating ADR-007's piano row; merging; any push.

**Never**
- Use CH keys charts as truth.
- Use train or validation MAESTRO pieces.
- Touch `out/bench/*/mixes/*.wav` of earlier benches (cache keys depend on their bytes) or delete caches.
- Weaken or delete a test or check to make a criterion pass.
- Redistribute MAESTRO-derived mixes (CC BY-NC-SA 4.0; they stay local on `F:`).

## 10. Limits of this design (stated up front)

- The mix is a clean sum of a Disklavier piano and CH stems: no shared room, no bleed, no mastering. It is controlled, not natural.
- MAESTRO is classical solo piano; pop piano parts differ (chords, rhythm patterns). Pop piano covers remain untested; Tier C is chord-only.
- Demucs may have seen some CH-style audio in training; the backing could be unusually easy. The backing-only control and contamination check guard against the wrong direction (leaking piano), not this one.
- One 60 s excerpt per piece; long-range structure is not tested.

## 12. Research basis (web search, 2026-11-10; search summaries only, papers not read in full)

- **No standard benchmark exists** for "separate-then-transcribe versus transcribe the mixture" on piano. Searches found no
  such study; the closest are joint separation/transcription papers. So this design is original, not copied from a standard.
- **Precedent for the mixing approach:** [Simultaneous Separation and Transcription of Mixtures](https://arxiv.org/pdf/1910.12621)
  evaluates on mixes of independent datasets (MAPS piano + GuitarSet guitar, "incoherent" mixes) with mir_eval onset/offset F1.
  Our scoring matches that. A [study of audio mixing methods for piano transcription in violin-piano ensembles](https://arxiv.org/pdf/2305.13758)
  exists; its findings could not be extracted, so they are **not used** here and should be read before the run.
- **Synthetic-versus-real risk is real:** [REAL-M](https://arxiv.org/pdf/2110.10812) (speech) argues simulated mixtures can mislead;
  a [classical-ensembles study](https://arxiv.org/html/2505.17823v1) reports about 6 dB SDR on synthetic data versus about 0.3 dB on real
  recordings. This is why section 4a exists and why section 10 lists the limits.
- **Alternatives checked and rejected as truth:** [POP909](https://arxiv.org/abs/2008.07142) has piano arrangements aligned to
  the original pop audio, but the audio is the full song, not a recording of that piano part, so the MIDI is not a valid
  truth for the piano in the mix. [Pop2Piano](https://arxiv.org/pdf/2211.00895v2.pdf) labels are themselves automatic
  piano transcriptions, which is circular with ByteDance. Slakh is the only mixed, aligned pop dataset (synthetic).
- **Possible extra metric:** [notewise SDR for separated piano](https://www.audiolabs-erlangen.de/resources/MIR/2024-ISMIR-PianoSepEval)
  (Özer et al.) is a piano-specific separation measure; optional, not required.
- **Model mismatch:** joint-training work ([Jointist](https://arxiv.org/pdf/2302.00286)) reports gains when separation and
  transcription are trained together, and a student report notes that separator/transcriber mismatch hurts. ByteDance was
  not trained on separated stems, so a "no gain" result here applies to this off-the-shelf pairing, not to stems in general.

## 11. Open questions (default in brackets)

1. Levels +0 / −6 / −12 dB [yes]. Add −18 dB for a hard case [no].
2. Include `htdemucs_ft other` [yes; costs about 2 h of the 8].
3. Backing only from CH songs; synthetic Slakh backing as an extra arm [no].
