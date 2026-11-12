"""`detect.tempo` and `detect.sections` stages: fill `song.tempo` and `song.sections` (T13c; F2.2).

    detect.tempo      STRUM's grid (`detect.strum_tempo`) cross-checked against beat-this's beats
                      (`detect.rhythm`) by `t2.tempo.reconcile.reconcile_tempo` (ADR-010). The map keeps
                      STRUM's tempo; time signatures and beats come from beat-this; the disagreement
                      spans go to `AnalysisFile.review` (target `song.tempo`, flag `tempo_disagreement`).
    detect.sections   STRUM's section heuristic on the full mix (T13b), at STRUM's tempo. CPU only.

Both are JSON-output stages so the T8c cache can hold them. If `detect.rhythm` fails, `detect.tempo` is
skipped by the runner; `tempo_field` then falls back to STRUM's map alone (no beats, no spans,
confidence `None`) so the file still has a tempo map. `detect.sections` raises no review spans: its
labels are low-trust (T13b findings) and it gives no confidence.

`load_sections_adapter()` is the test-injection point for sections, looked up at call time.
"""

import dataclasses
import importlib
from collections.abc import Callable
from typing import Any

from t2.detect import song as song_detect
from t2.detect import strum_tempo
from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance, ReviewSpan
from t2.schema.events import Beat, Section, TempoChange, TempoMap, TimeSignature
from t2.tempo import reconcile
from t2.util.errors import StageError

TEMPO_STAGE = "detect.tempo"
SECTIONS_STAGE = "detect.sections"
STAGE_VERSION = "1"
TEMPO_DETECTOR = "strum.tempo"  # ADR-008 default; beat-this is the cross-check
SECTIONS_DETECTOR = "strum.sections"
SECTIONS_MODULE = "t2.transcribe.strum_sections"

SectionsFn = Callable[..., Any]


# -- JSON <-> schema -----------------------------------------------------------------------------


def tempo_map_to_dict(tm: TempoMap) -> dict[str, Any]:
    return dataclasses.asdict(tm)


def tempo_map_from_dict(d: dict[str, Any]) -> TempoMap:
    return TempoMap(
        tempos=[TempoChange(**t) for t in d["tempos"]],
        time_signatures=[TimeSignature(**t) for t in d["time_signatures"]],
        beats=[Beat(**b) for b in d["beats"]],
        resolution=d.get("resolution"),
    )


def span_to_dict(s: ReviewSpan) -> dict[str, Any]:
    d = dataclasses.asdict(s)
    d["flags"] = list(s.flags)
    return d


def span_from_dict(d: dict[str, Any]) -> ReviewSpan:
    return ReviewSpan(**{**d, "flags": tuple(d.get("flags", ()))})


# -- detect.tempo --------------------------------------------------------------------------------


def tempo_stage() -> Stage:
    """Reconcile STRUM's grid with beat-this's beats."""
    settings = {"detector": TEMPO_DETECTOR, "reconcile_version": reconcile.VERSION}
    deps = ("ingest", strum_tempo.STAGE_NAME, song_detect.RHYTHM)

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        try:
            grid = reconcile.StrumGrid.from_dict(inputs[strum_tempo.STAGE_NAME])
            beats = song_detect.beats_from_outputs(inputs[song_detect.RHYTHM])
            duration = inputs["ingest"].get("duration")
            res = reconcile.reconcile_tempo(grid, beats, duration=duration)
        except StageError:
            raise
        except Exception as e:
            raise StageError(
                TEMPO_STAGE,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy="re-run with --force detect.tempo; if it repeats, report the song",
            ) from e
        return {
            "tempo_map": tempo_map_to_dict(res.tempo_map),
            "review": [span_to_dict(s) for s in res.review],
            "confidence": res.confidence,
            "stats": res.stats,
        }

    return Stage(TEMPO_STAGE, STAGE_VERSION, run, settings=settings, deps=deps)


def _failed(by: Provenance, rec: StageRecord | None) -> Detected[Any]:
    status = rec.status if rec and rec.status in ("failed", "skipped") else "failed"
    return Detected(
        by=by,
        status=status,
        error=(rec.error if rec else "") or "stage did not run",
        remedy=(rec.remedy if rec else "") or None,
        seconds=round(rec.seconds, 3) if rec else None,
    )


def tempo_field(
    rec: StageRecord | None,
    strum_rec: StageRecord | None,
    version: str,
    inputs: tuple[str, ...],
) -> tuple[Detected[TempoMap], list[ReviewSpan]]:
    """`song.tempo` and its review spans from the stage records.

    With `detect.tempo` ok: the reconciled map. Otherwise, if STRUM's tempo is there, its map alone
    (no beat-this check, `confidence=None`, settings say so); otherwise the failure.
    """
    by = Provenance(detector=TEMPO_DETECTOR, version=version, inputs=inputs)
    if rec is not None and rec.status == "ok" and rec.outputs is not None:
        o = rec.outputs
        by.settings = {"cross_check": "beat_this", **o["stats"]}
        field = Detected(
            by=by,
            status="ok",
            value=tempo_map_from_dict(o["tempo_map"]),
            confidence=o["confidence"],
            seconds=None if rec.hit else round(rec.seconds, 3),
        )
        return field, [span_from_dict(s) for s in o["review"]]
    if strum_rec is not None and strum_rec.status == "ok" and strum_rec.outputs is not None:
        res = reconcile.reconcile_tempo(reconcile.StrumGrid.from_dict(strum_rec.outputs), [])
        by.settings = {
            "cross_check": "none",
            "reason": (rec.error if rec else "") or "detect.tempo did not run",
            **res.stats,
        }
        return Detected(by=by, status="ok", value=res.tempo_map, confidence=None), []
    if rec is None and strum_rec is None:  # stages absent from this run: stays pending
        return Detected(by=by), []
    return _failed(by, rec if rec is not None else strum_rec), []


# -- detect.sections -----------------------------------------------------------------------------


def load_sections_adapter() -> SectionsFn:
    """Import `detect_sections` lazily (loads STRUM on first call)."""
    try:
        return importlib.import_module(SECTIONS_MODULE).detect_sections
    except (ImportError, AttributeError) as e:
        raise StageError(
            SECTIONS_STAGE,
            f"{SECTIONS_MODULE} unavailable: {e}",
            remedy="STRUM sections adapter not installed (T13b)",
        ) from e


def sections_stage(adapter: SectionsFn | None = None) -> Stage:
    """STRUM's section heuristic on the full mix, at STRUM's tempo."""
    settings = {"detector": SECTIONS_DETECTOR, "adapter_version": "1"}

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        t = inputs[strum_tempo.STAGE_NAME]
        try:
            fn = adapter or load_sections_adapter()
            res = fn(
                ctx.audio_path,
                tempo_bpm=t["tempo_bpm"],
                phase_offset_ms=t["phase_offset_ms"],
                device="auto",
            )
        except StageError:
            raise
        except Exception as e:
            remedy = getattr(e, "remedy", None) or "check the audio decodes; run `t2 doctor`"
            raise StageError(
                SECTIONS_STAGE, f"{type(e).__name__}: {str(e)[:300]}", remedy=remedy
            ) from e
        return {
            "sections": [dataclasses.asdict(s) for s in res.sections],
            "tempo_bpm": t["tempo_bpm"],
            "runtime_s": res.seconds,
            "warnings": list(res.warnings),
            "adapter_settings": dict(res.settings),
        }

    return Stage(
        SECTIONS_STAGE,
        STAGE_VERSION,
        run,
        settings=settings,
        deps=("ingest", strum_tempo.STAGE_NAME),
    )


def sections_field(
    rec: StageRecord | None, version: str, inputs: tuple[str, ...]
) -> Detected[list[Section]]:
    """`song.sections` from the stage record."""
    by = Provenance(detector=SECTIONS_DETECTOR, version=version, inputs=inputs)
    if rec is None:
        return Detected(by=by)
    if rec.status != "ok" or rec.outputs is None:
        return _failed(by, rec)
    o = rec.outputs
    by.settings = dict(o.get("adapter_settings", {}))
    return Detected(
        by=by,
        status="ok",
        value=[Section(**s) for s in o["sections"]],
        confidence=None,
        seconds=None if rec.hit else o.get("runtime_s"),
    )


def stages() -> list[Stage]:
    """Both stages, in run order."""
    return [tempo_stage(), sections_stage()]
