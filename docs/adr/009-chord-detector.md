# ADR-009: Chord detector (chroma by default, Chordino optional)

Status: **Proposed** (T9, 2026-11-11). Answers SPEC §10 open question 1. Aaron confirms at Checkpoint 2.
Code: `engine/t2/detect/` (v1 copies and `song.py`, the T8c stages). Serves: SPEC F2.2, AC7, AC11.

## Context

v1's main chord detector is Chordino, a Vamp plugin run through the Python `vamp` host. `vamp` 1.1.0 does not
build on Windows (it uses POSIX `ssize_t`), so v1 patched it and built a wheel with MSVC. SPEC AC11 says a fresh
Windows install must work with no manual Python or MSVC steps. v1's fallback is a chroma template recognizer.
Open question 1 asked whether to ship a prebuilt wheel, make the chroma recognizer the default, or try a
learned model.

## What was tried (2026-11-11, Windows 11, Python 3.12)

1. **PyPI wheel:** `pip download vamp==1.1.0 --only-binary=:all: --platform win_amd64 --python-version 3.12`
   finds nothing. PyPI has the sdist only, so `uv add vamp` needs MSVC. Stopped there, per the task.
2. **v1's prebuilt wheel** (`piano-transcriber/wheels/vamp-1.1.0-cp312-cp312-win_amd64.whl`, 100 KB, built once
   from `patches/vamp-msvc-ssize_t.patch`): `uv pip install <wheel>` works with no compiler. `vamp` then lists
   `nnls-chroma:chordino` and `nnls-chroma:tuning` because the Vamp Plugin Pack is installed on this machine
   (`C:\Program Files\Vamp Plugins`). So Chordino is usable here, but only with two extras outside `uv sync`:
   the wheel, and the plugin DLLs (the Pack installer; NNLS-Chroma is GPL-2.0-or-later, loaded as a separate
   binary, not linked).
3. **Chordino against the chroma recognizer** on three real songs (full mixes, beat grid from `beat-this`):

| Song | Chordino segments | Chordino time | chroma, v1 defaults | chroma, T9 settings |
|---|---|---|---|---|
| Wolfmother, Back Round (240 s) | 162 | 7.3 s | 0 chords | 109 chords |
| A Day To Remember, Best Of Me (208 s) | 119 | 7.0 s | 0 chords | 96 chords |
| Foo Fighters, Everlong (253 s) | 114 | 7.6 s | 0 chords | 93 chords |

   v1's chroma defaults (no-chord prior 0.80, Viterbi self-transition 0.90) decode every real mix as "no
   chord". v1's own `docs/limitations.md` reports the same collapse: the defaults were tuned on synthetic
   chords. With a no-chord prior of 0.60 and self-transition 0.55 (the T9 settings, kept in the stage's
   `settings` so they are in the cache key and in `analysis.json`), per-beat **root agreement with Chordino**
   is 58% / 51% / 67% on the mix and 73% / 61% / 65% when the chroma is computed on bass + keys + guitar
   stems. **Chordino is a reference here, not ground truth.** No chord ground truth exists in this repo yet
   (v1 Tiers C and D are unpopulated), so these numbers say how often the two agree, not which is right.

## Decision

1. **`v1.chords.chroma` stays the default detector** (ADR-008 table unchanged), run with the T9 settings above.
   It needs no wheel and no plugin, so the default install keeps AC11.
2. **Chordino is optional, not a default stage.** If `vamp` and the Vamp Plugin Pack are present, the copied
   `t2.detect.chords_chordino` and `t2.detect.chords.detect_chords` (v1's cross-check ensemble) work as in v1.
   Shipping them is a separate packaging decision: it needs the 100 KB wheel vendored into the installer and a
   GPL plugin bundled or fetched at install time. Not taken here.
3. **Tuning has the same dependency.** `v1.tuning` reads `nnls-chroma:tuning` through `vamp`. Without it the
   `detect.tuning` stage records `failed` with a remedy and the run still finishes (AC7). A librosa
   `estimate_tuning` fallback would remove the dependency; not built.
4. **Chroma output is rough.** Mean field confidence is about 0.03 to 0.05, sevenths are over-predicted on
   rock (`maj7`, `min7` priors are near the triads'), and beat-rate switching is 17% of beats. The chart
   tasks (T17+) should treat `song.chords` as a hint, not as truth, until T15 or S-tasks measure it.

## Consequences

- Better inputs should be tested before any learned model: stems instead of the mix gave +7 points of root
  agreement. Chords then depend on the separation stages (a failed model would skip them), so it is left to
  Aaron and T13/T15 rather than done silently.
- If chord accuracy matters for charts, the next candidates are a learned chord model (needs a licence check)
  or Chordino shipped as in decision 2. Either needs a reference set with chord labels first.
- A `vamp` line is deliberately **not** in `pyproject.toml`: the PyPI sdist breaks `uv sync` without MSVC.
