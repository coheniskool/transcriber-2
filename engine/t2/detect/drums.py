"""`detect.drums` stage: drum stem -> `parts["drums"]` (T10b; SPEC F2.2, ADR-008, AC7).

The stage depends on `separate.htdemucs_ft` and `detect.strum_tempo` (T11: the shared STRUM tempo
analysis of the full mix, as STRUM's own pipeline does), reads the drum stem, and calls the STRUM
adapter. One module-level injection point, looked up at call time so tests can replace it:

    load_adapter() -> transcribe_drums callable
        default imports `t2.transcribe.strum_drums.transcribe_drums` lazily; a missing module is a
        failed stage with remedy "STRUM drum adapter not installed (T10a)"

`drums_stage(adapter=..., tempo=...)` also takes them directly; a `tempo` callable
`(stem, mix) -> (tempo_bpm, phase_offset_ms, source_name)` replaces the stage's tempo input (tests). Outputs are JSON (hits as dicts) so the
T8c cache can store them; `drums_field` rebuilds the `Detected[Track]` for `analysis.json`.
"""

import importlib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from t2.detect import strum_tempo
from t2.emit import emit
from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance
from t2.schema.events import DrumHit, NoteFlag, Track
from t2.transcribe.drum_types import DrumResult
from t2.util.errors import StageError

STAGE_NAME = "detect.drums"
STAGE_VERSION = "5"  # 5: R21e hit time is the pre-snap V14 onset, strum_time beside it, rule-added share in stats; 4: R1 logs drum-stem RMS and the STRUM envelope screen; 3: T11 tempo comes from detect.strum_tempo (2: T10a real adapter)
DETECTOR = "strum.drums"
UPSTREAM = "separate.htdemucs_ft"
ADAPTER_MODULE = "t2.transcribe.strum_drums"
MISSING_REMEDY = "STRUM drum adapter not installed (T10a)"
#: Bumped with `t2.transcribe.strum_drums.ADAPTER_VERSION`; part of the cache key via settings.
ADAPTER_VERSION = "3"

Adapter = Callable[..., DrumResult]
TempoSource = Callable[[Path, Path], tuple[float, float, str]]


def load_adapter() -> Adapter:
    """Import `transcribe_drums` lazily; StageError when the module is not there."""
    try:
        return importlib.import_module(ADAPTER_MODULE).transcribe_drums
    except (ImportError, AttributeError) as e:
        raise StageError(
            STAGE_NAME, f"{ADAPTER_MODULE} unavailable: {e}", remedy=MISSING_REMEDY
        ) from e


def hit_to_dict(h: DrumHit) -> dict[str, Any]:
    d = asdict(h)
    d["flags"] = [str(f) for f in h.flags]
    return d


def hit_from_dict(d: dict[str, Any]) -> DrumHit:
    d = {k: v for k, v in d.items() if k != "strum_time"}  # v5 stage-record field, not on DrumHit
    return DrumHit(**{**d, "flags": tuple(NoteFlag(f) for f in d.get("flags", ()))})


def hits_with_strum_time(hits: list[DrumHit], strum_times: list[float]) -> list[dict[str, Any]]:
    """Stage-record hits: `time` is the pre-snap onset (v5), `strum_time` STRUM's snapped time.

    No `strum_time` when the adapter gave none (fakes). Ticks are not stored here: they are
    quantised at chart-writing time against the final tempo map (T17)."""
    out = [hit_to_dict(h) for h in hits]
    if len(strum_times) == len(out):
        for d, st in zip(out, strum_times, strict=True):
            d["strum_time"] = st
    return out


def drums_stage(adapter: Adapter | None = None, tempo: TempoSource | None = None) -> Stage:
    """Build the stage. `adapter` defaults to `load_adapter()`; `tempo` to the `detect.strum_tempo` outputs."""
    settings = {"detector": DETECTOR, "device": "auto", "adapter_version": ADAPTER_VERSION}

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        up = inputs[UPSTREAM]
        stem = ctx.dep_dirs[UPSTREAM] / up["stems"]["drums"]["file"]
        try:
            fn = adapter or load_adapter()
            if tempo:
                bpm, phase, tempo_source = tempo(stem, ctx.audio_path)
            else:
                t = inputs[strum_tempo.STAGE_NAME]
                bpm, phase, tempo_source = t["tempo_bpm"], t["phase_offset_ms"], t["source"]
            res = fn(stem, tempo_bpm=bpm, phase_offset_ms=phase, device="auto")
        except StageError:
            raise
        except NotImplementedError as e:
            raise StageError(
                STAGE_NAME, f"drum tempo source not available: {e}", remedy=MISSING_REMEDY
            ) from e
        except Exception as e:
            raise StageError(
                STAGE_NAME,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy="run `t2 doctor`; check GPU memory, then re-run with --force detect.drums",
            ) from e
        try:  # R1: log the drum stem RMS against STRUM's in-envelope screen
            from t2.ingest.guard import drum_envelope

            env = drum_envelope(stem)
        except Exception:  # noqa: BLE001 - a failed measurement must not cost the hits
            env = {}
        if env:
            emit(type="info", stage=STAGE_NAME, check="drum_envelope", **env)
        stats = dict(getattr(res, "stats", {}))
        if stats:
            emit(type="info", stage=STAGE_NAME, check="drum_onsets", **stats)
        return {
            **env,
            "tempo_bpm": bpm,
            "phase_offset_ms": phase,
            "tempo_source": tempo_source,
            "device": res.device_used,
            "peak_vram_mb": res.peak_vram_mb,
            "runtime_s": res.seconds,
            "hits": hits_with_strum_time(res.hits, getattr(res, "strum_times", [])),
            "drum_stats": stats,
            "fallback": getattr(res, "fallback", None),
            "warnings": list(getattr(res, "warnings", [])),
            "dropped": dict(getattr(res, "dropped", {})),
            "adapter_settings": dict(getattr(res, "settings", {})),
        }

    return Stage(
        STAGE_NAME, STAGE_VERSION, run, settings=settings, deps=(UPSTREAM, strum_tempo.STAGE_NAME)
    )


def drums_field(rec: StageRecord | None, version: str = "") -> Detected[Track]:
    """`parts.drums` from the stage record (pending-shaped failure when absent)."""
    by = Provenance(detector=DETECTOR, version=version, inputs=("stems.drums",))
    if rec is None or rec.status != "ok" or rec.outputs is None:
        status = rec.status if rec and rec.status in ("failed", "skipped") else "failed"
        return Detected(
            by=by,
            status=status,
            error=(rec.error if rec else "") or "stage did not run",
            remedy=(rec.remedy if rec else "") or None,
        )
    o = rec.outputs
    by.settings = {
        "tempo_bpm": o["tempo_bpm"],
        "phase_offset_ms": o["phase_offset_ms"],
        "tempo_source": o["tempo_source"],
        **({"adapter": o["adapter_settings"]} if o.get("adapter_settings") else {}),
        **({"fallback": o["fallback"]} if o.get("fallback") else {}),
        **({"dropped": o["dropped"]} if o.get("dropped") else {}),
        **({"drum_stats": o["drum_stats"]} if o.get("drum_stats") else {}),
    }
    track = Track(part="drums", hits=[hit_from_dict(h) for h in o["hits"]])
    return Detected(by=by, status="ok", value=track, seconds=o.get("runtime_s"))
