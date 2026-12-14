# Fixes before T17a: keys stem doubling, non-ASCII chart text (2026-12-14)

**Status: done.**

## 1. Guitar played twice (export only)

Change in `engine/t2/charts/song_folder.py`. Run outputs, stage caches and detector inputs are unchanged.

When the keys stem is a model's `other` output:
- **`keys.ogg` is not written.**
- **`song.ogg` = source mix minus the exported drums, bass, guitar and vocals stems**, so it holds keys, anything
  else, and whatever those four models missed. Written to the encoder as float, so it does not clip.
- Stems input with all four of those stems supplied: the folder's own backing track goes to `song.ogg` as before. With
  no backing track but a full-mix file, the residual is used. With neither, the source is only the stems' sum, so
  there is no `song.ogg`.
- A supplied (real) keys stem is exported as before.

### Options measured
Run outputs in `F:\transcriber-2\out\cp2-packet\`, `htdemucs_6s` piano from the song cache. Arrays before Ogg encoding.
"SNR" is the sum of the exported stems against the source mix; "proj" is how much of the guitar stem is in the extra file.
Each cell: SNR dB / proj.

| Option | wolfmother | youtube-dead-wrong | youtube-baltic-levity |
|---|---|---|---|
| A: keys = `other` (before) | 6.3 / 1.015 | 7.1 / 1.004 | 10.8 / 1.283 |
| B: keys = `other` - guitar | 16.5 / 0.015 | 18.8 / 0.004 | 14.3 / 0.283 |
| C: keys = 6s piano | 14.9 / 0.000 | 16.6 / 0.000 | 5.4 / 0.147 |
| **D: song = mix - 4 stems (chosen)** | exact / 0.049 | exact / 0.037 | exact / 0.320 |
| E: keys = 6s piano, song = the rest | exact / 0.000 + 0.049 | exact / 0.000 + 0.037 | exact / 0.147 + 0.173 |
| F: no keys, no song | 14.9 / - | 16.6 / - | 1.3 / - |

E ties D on the sum. Not chosen: it needs the song cache (export only reads the run output), and the 6s piano stem is
near-silent on two of the three songs (-64 and -66 dB against the mix; -5 dB on baltic-levity). ADR-007 says the same.

### Real export, measured on the written `.ogg` files
Old module (from `HEAD`) against new; folders in `F:\transcriber-2\out\fixes-keys\{before,after}\`.

| Song | Extra file vs guitar: corr / proj | Guitar in sum / in mix | SNR of sum vs mix |
|---|---|---|---|
| wolfmother-back-round | keys 0.955 / 1.005 -> song 0.124 / 0.047 | 1.684 -> 0.993 | 6.4 -> 23.6 dB |
| youtube-dead-wrong | keys 0.957 / 0.989 -> song 0.101 / 0.034 | 1.670 -> 0.991 | 7.3 -> 23.2 dB |
| youtube-baltic-levity | keys 0.318 / 1.270 -> song 0.081 / 0.317 | 1.675 -> 0.996 | 10.8 -> 27.6 dB |

## 2. Non-ASCII chart text

- `.mid` (`midi_meta.py`, `midi_notes.py`): each text event is UTF-8 when valid, else latin-1, decoded before any
  `strip()` (latin-1 0x85 and 0xA0 count as blank).
- `.chart` (`chart_reader.py`): had the matching fault (`errors="replace"` turned a lone 0xE9 into U+FFFD). Each line
  is now UTF-8 (BOM tolerant) with latin-1 fallback.
- `midi_write.py` had to change with the reader: it wrote parsed `.mid` text as latin-1, which raises on decoded
  characters above U+00FF. It now always writes UTF-8, so a latin-1 `.mid` rewritten is parse-equal, not byte-equal.
- One assertion in `test_charts_midi_write.py` expected the mojibake and was updated.

## Checks
- `pytest tests/unit -q`: 2231 passed, 3 skipped, 1 deselected (CUDA hidden).
- `ruff check .`: only the 3 errors in `scripts/r33_eval.py`.
- `scripts/t17b_roundtrip.py`: 20/20 equal, 324,117 events.

## Limits
- No keys audio is separate any more for separated runs: a keys chart has nothing to mute in Clone Hero.
- baltic-levity's 0.317 in `song.ogg` is guitar-stem content the models left in the rest (6s guitar is weak). The sum
  still has the guitar once, but muting guitar leaves that part audible.
- Stems input with only some of the four stems supplied and no full-mix file: if the summed mix was scaled down to avoid
  clipping, the residual keeps a faint inverted copy of the supplied stems. Not measured.
- Not loaded in Clone Hero. SPEC F3.2 lists `keys.ogg` among the stem names; no document was changed.
