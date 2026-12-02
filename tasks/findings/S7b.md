# S7b: reduction dataset (2026-12-01)

Code: `engine/t2/style/reduction_dataset.py` (run `python -m t2.style.reduction_dataset` from `engine/`, CPU only, about 20 min).
Tests: `engine/tests/unit/test_style_reduction_dataset.py` (6). Data is outside git: `F:\transcriber-2\style\reduction\`
(`train|val|test.jsonl.gz`, `counts.json`, `aliases.json`; rows use hash aliases, no titles).

## What it is
Tier 1 gold songs (1,649) parsed with S2's readers (`read_midi_chart` / `read_chart_file`). Per part, every step of
Expert>Hard>Medium>Easy where both sides have events becomes one pair: tick rows for source and target, ticks per
quarter note, tempo and time-signature maps, and the source's star power / solo / fill spans. Splits are S1's
(`gold-set.json` `split`), so versions stay together and the artist cap was applied by S1. Vocals, pro and GHL parts are not paired.

## Counts (pairs = songs with both difficulties of the step)
| part | expert>hard | hard>medium | medium>easy |
|---|---|---|---|
| guitar | 1,635 | 1,635 | 1,635 |
| bass | 1,630 | 1,630 | 1,631 |
| drums | 1,632 | 1,632 | 1,632 |
| keys | 394 | 394 | 394 |
| rhythm | 2 | 2 | 2 |

Source notes: guitar 1.91M / 1.38M / 0.86M, bass 1.21M / 0.95M / 0.63M, drums 2.56M / 2.04M / 1.51M, keys 270k / 211k / 141k.
Songs: **1,643** (train 1,274 · val 184 · test 185); pairs 12,325 / 1,812 / 1,743. Rhythm has too few songs to train or score.

## Not built
6 songs failed to read (5 EOFError, 1 OSError: truncated or unreadable files); skipped and counted, not retried.

## AC-S11
`check_dataset` = S1's `check_gold` (artist cap 10, no song in two splits) plus "split equals the gold split". 0 problems on the real
dataset; the test also catches a leaked song, an over-cap artist and a moved split.
