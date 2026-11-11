"""`detect.drums` stage: drum stem -> `parts["drums"]` (T10b; SPEC F2.2, ADR-008, AC7).

The stage depends on `separate.htdemucs_ft`, reads its drum stem, gets a tempo and phase from
`drum_tempo`, and calls the STRUM adapter. Two module-level injection points, both looked up at call
time so tests (and T10a) can replace them:

    drum_tempo(stem, mix) -> (tempo_bpm, phase_offset_ms, source_name)
        default (T10a): STRUM's `analyze_audio` on the full mix, as STRUM's own pipeline does
    load_adapter() -> transcribe_drums callable
        default imports `t2.transcribe.strum_drums.transcribe_drums` lazily; a missing module is a
        failed stage with remedy "STRUM drum adapter not installed (T10a)"

`drums_stage(adapter=..., tempo=...)` also takes them directly. Outputs are JSON (hits as dicts) so the
T8c cache can store them; `drums_field` rebuilds the `Detected[Track]` for `analysis.json`.
"""

import importlib
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance
from t2.schema.events import DrumHit, NoteFlag, Track
from t2.transcribe.drum_types import DrumResult
from t2.util.errors import StageError

STAGE_NAME = "detect.drums"
STAGE_VERSION = "2"  # 2: T10a real adapter + STRUM tempo from the mix
DETECTOR = "strum.drums"
UPSTREAM = "separate.htdemucs_ft"
ADAPTER_MODULE = "t2.transcribe.strum_drums"
MISSING_REMEDY = "STRUM drum adapter not installed (T10a)"
#: Bumped with `t2.transcribe.strum_drums.ADAPTER_VERSION`; part of the cache key via settings.
ADAPTER_VERSION = "1"

Adapter = Callable[..., DrumResult]
TempoSource = Callable[[Path, Path], tuple[float, float, str]]


def drum_tempo(stem: Path, mix: Path) -> tuple[float, float, str]:
    """(tempo_bpm, phase_offset_ms, source_name) for STRUM's snap grid (T10a).

    STRUM's `process_song` takes tempo and phase from the full mix, not the drum stem, so this does
    too; `stem` is accepted for other tempo sources. T13a reconciles this grid with `beat-this`.
    """
    from t2.transcribe.strum_drums import strum_tempo

    t = strum_tempo(mix)
    return t["tempo_bpm"], t["phase_offset_ms"], t["source"]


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
    return DrumHit(**{**d, "flags": tuple(NoteFlag(f) for f in d.get("flags", ()))})


def drums_stage(adapter: Adapter | None = None, tempo: TempoSource | None = None) -> Stage:
    """Build the stage. `adapter`/`tempo` default to the module-level `load_adapter()`/`drum_tempo`."""
    settings = {"detector": DETECTOR, "device": "auto", "adapter_version": ADAPTER_VERSION}

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        up = inputs[UPSTREAM]
        stem = ctx.dep_dirs[UPSTREAM] / up["stems"]["drums"]["file"]
        try:
            fn = adapter or load_adapter()
            bpm, phase, tempo_source = (tempo or drum_tempo)(stem, ctx.audio_path)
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
        return {
            "tempo_bpm": bpm,
            "phase_offset_ms": phase,
            "tempo_source": tempo_source,
            "device": res.device_used,
            "peak_vram_mb": res.peak_vram_mb,
            "runtime_s": res.seconds,
            "hits": [hit_to_dict(h) for h in res.hits],
            "fallback": getattr(res, "fallback", None),
            "warnings": list(getattr(res, "warnings", [])),
            "dropped": dict(getattr(res, "dropped", {})),
            "adapter_settings": dict(getattr(res, "settings", {})),
        }

    return Stage(STAGE_NAME, STAGE_VERSION, run, settings=settings, deps=(UPSTREAM,))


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
    }
    track = Track(part="drums", hits=[hit_from_dict(h) for h in o["hits"]])
    return Detected(by=by, status="ok", value=track, seconds=o.get("runtime_s"))
