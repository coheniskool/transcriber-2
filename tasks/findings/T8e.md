# T8e findings: real-song check and re-run timing

## Result

- Validator (0 errors): **PASS** (0 errors on run 1 and again after run 2)
- Second run wall time under 30 s (AC6): **PASS** (1.02 s wall, all five stages hit)
- Run 1 (cold): completed, all five stems `ok`, no failed stems.

## Numbers

Run 1 (cold):
- Wall time (Measure-Command, incl. `uv run` start-up): 124.19 s
- Engine-reported `seconds`: 122.591
- Per-stage (hit=False for all):
  - ingest: 0.40 s
  - separate.htdemucs_ft: 52.91 s
  - separate.htdemucs_6s: 18.73 s
  - separate.melband_roformer: 33.16 s
  - separate.htdemucs: 17.30 s
- Peak VRAM: 2216.4 MB
- Validator error count: 0
- Stem statuses: drums ok, bass ok, guitar ok, keys ok, vocals ok

Run 2 (re-run, unchanged inputs):
- Wall time (AC6 number, incl. `uv run` start-up): 1.02 s
- Engine-reported `seconds`: 0.093
- Per-stage (hit=True for all):
  - ingest: 0.007 s
  - separate.htdemucs_ft: 0.035 s
  - separate.htdemucs_6s: 0.006 s
  - separate.melband_roformer: 0.005 s
  - separate.htdemucs: 0.006 s
- Validator error count after run 2: 0
- Stored `run.seconds` in analysis.json after run 2: 0.073; `peak_vram_mb` carried over as 2216.4

Unit tests: `uv run pytest tests/unit -q` gave 257 passed, 1 deselected (26.55 s).

## Commands

```
Measure-Command { uv run t2 run "M:\_Organized\Songs\Wolfmother - Back Round\song.opus" --out "F:\transcriber-2\out\t8e\wolfmother-back-round" | Out-File "$env:TEMP\t8e-run1.jsonl" -Encoding utf8 }
Measure-Command { uv run t2 run "M:\_Organized\Songs\Wolfmother - Back Round\song.opus" --out "F:\transcriber-2\out\t8e\wolfmother-back-round" | Out-File "$env:TEMP\t8e-run2.jsonl" -Encoding utf8 }
uv run python -c "from t2.schema import io; import json; p=r'F:\transcriber-2\out\t8e\wolfmother-back-round\analysis.json'; e=io.validate(json.load(open(p,encoding='utf-8'))); print(len(e), e[:5]); af=io.load(p); print({k:v.status for k,v in af.stems.items()}); print(af.run.peak_vram_mb, af.run.seconds, [(s.stage, s.hit, round(s.seconds,2)) for s in af.run.stages])"
uv run pytest tests/unit -q
```

Working directory for all commands: `C:\Users\aaron\Projects\transcriber-2\engine`.

## Not measured

- Output quality of the stems and analysis beyond the validator (no listening or musical check).
- Peak VRAM for run 2: the value in analysis.json is carried over from run 1; run 2 did no separation, so no new peak was measured.
- Run 2 wall time was measured with the output folder already populated by run 1; no cold-cache run beyond run 1 was done.
- Unit test run deselected 1 test (pytest reported "1 deselected"); its reason was not investigated.
- Engine-internal timing of the `uv run` start-up was not separated from wall time.
