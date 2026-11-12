"""`detect.strum_tempo` stage (T11): STRUM's grid-aligned tempo analysis of the full mix, done once.

STRUM's drum, guitar and bass calls all want `tempo_bpm` (the drums also the phase), and the analysis
takes 15-30 s, so it is its own stage that those stages depend on (T13c reads it too). It depends only
on `ingest` and reads the original audio file, as STRUM's `process_song` does.

Output keys: `tempo_bpm`, `phase_offset_ms`, `tempo_events` (`[[seconds, bpm], ...]`), `source`.

`compute_tempo(mix) -> dict` is the test-injection point, looked up at call time; `strum_tempo_stage`
also takes it directly. A failure is a `StageError`, so the stages that depend on it are skipped.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from t2.jobs import Outputs, Stage, StageContext
from t2.util.errors import StageError

STAGE_NAME = "detect.strum_tempo"
STAGE_VERSION = "1"
SOURCE = "strum.analyze_audio"

TempoFn = Callable[[Path], dict[str, Any]]


def compute_tempo(mix: Path) -> dict[str, Any]:
    """STRUM's `analyze_audio` on the full mix (lazy import: loads STRUM)."""
    from t2.transcribe.strum_drums import strum_tempo

    return strum_tempo(mix)


def strum_tempo_stage(tempo: TempoFn | None = None) -> Stage:
    """Build the stage. `tempo` defaults to the module-level `compute_tempo` (looked up at run time)."""

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        try:
            t = (tempo or compute_tempo)(ctx.audio_path)
            return {
                "tempo_bpm": float(t["tempo_bpm"]),
                "phase_offset_ms": float(t["phase_offset_ms"]),
                "tempo_events": [[float(s), float(b)] for s, b in t.get("tempo_events", [])],
                "source": str(t.get("source", SOURCE)),
            }
        except StageError:
            raise
        except Exception as e:
            raise StageError(
                STAGE_NAME,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy="check the audio plays; run `t2 doctor`, then re-run with --force detect.strum_tempo",
            ) from e

    return Stage(STAGE_NAME, STAGE_VERSION, run, settings={"source": SOURCE}, deps=("ingest",))
