"""`detect.guitar` and `detect.bass` stages (T11; SPEC F2.2, ADR-008, AC7): stem -> `parts[...]`.

    detect.guitar   deps: separate.htdemucs_6s (guitar stem), detect.strum_tempo
    detect.bass     deps: separate.htdemucs_ft (bass stem),   detect.strum_tempo

Each reads its stem and the shared tempo, and calls the STRUM adapter. The backend
(`STRUM_GUITAR_BACKEND` / `STRUM_BASS_BACKEND`) is read when the stage is built and is part of the
stage settings, so changing it changes the cache key; the adapter then gets it explicitly.

`load_adapter(part)` is the test-injection point (looked up at call time); `part_stage(part, adapter=...)`
also takes one directly. Outputs are JSON (notes as dicts) so the T8c cache can store them;
`part_field` rebuilds the `Detected[Track]` for `analysis.json`.
"""

import importlib
import os
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from t2.detect import strum_tempo
from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance
from t2.schema.events import Note, NoteFlag, Track
from t2.transcribe.note_types import NoteResult
from t2.util.errors import StageError

STAGE_VERSION = "1"
ADAPTER_MODULE = "t2.transcribe.strum_guitar"
ADAPTER_VERSION = "2"  # mirrors strum_guitar.ADAPTER_VERSION; part of the cache key via settings
DEFAULT_BACKEND = "hybrid"

#: part -> (stage name, detector, upstream separation stage, stem name in its output)
PARTS: dict[str, tuple[str, str, str, str]] = {
    "guitar": ("detect.guitar", "strum.guitar", "separate.htdemucs_6s", "guitar"),
    "bass": ("detect.bass", "strum.bass", "separate.htdemucs_ft", "bass"),
}
ENV_VARS = {"guitar": "STRUM_GUITAR_BACKEND", "bass": "STRUM_BASS_BACKEND"}

Adapter = Callable[..., NoteResult]


def stage_name(part: str) -> str:
    return PARTS[part][0]


def load_adapter(part: str) -> Adapter:
    """Import the adapter's function for `part` lazily; StageError when it is not there."""
    try:
        return getattr(importlib.import_module(ADAPTER_MODULE), f"transcribe_{part}")
    except (ImportError, AttributeError) as e:
        raise StageError(
            stage_name(part),
            f"{ADAPTER_MODULE} unavailable: {e}",
            remedy="STRUM guitar/bass adapter not installed (T11)",
        ) from e


def note_to_dict(n: Note) -> dict[str, Any]:
    d = asdict(n)
    d["flags"] = [str(f) for f in n.flags]
    return d


def note_from_dict(d: dict[str, Any]) -> Note:
    return Note(**{**d, "flags": tuple(NoteFlag(f) for f in d.get("flags", ()))})


def current_backend(part: str) -> str:
    """The backend the environment selects for `part` (default hybrid)."""
    return os.environ.get(ENV_VARS[part], DEFAULT_BACKEND).lower()


def part_stage(part: str, adapter: Adapter | None = None, backend: str | None = None) -> Stage:
    """Build the `detect.<part>` stage. `adapter` defaults to `load_adapter(part)` at run time."""
    name, detector, upstream, stem_key = PARTS[part]
    backend = (backend or current_backend(part)).lower()
    settings = {
        "detector": detector,
        "backend": backend,
        "device": "auto",
        "adapter_version": ADAPTER_VERSION,
    }

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        stem = ctx.dep_dirs[upstream] / inputs[upstream]["stems"][stem_key]["file"]
        tempo = inputs[strum_tempo.STAGE_NAME]
        try:
            fn = adapter or load_adapter(part)
            res = fn(stem, tempo_bpm=tempo["tempo_bpm"], backend=backend, device="auto")
        except StageError:
            raise
        except Exception as e:
            raise StageError(
                name,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy=getattr(e, "remedy", "")
                or f"run `t2 doctor`; check GPU memory, then re-run with --force {name}",
            ) from e
        return {
            "backend": backend,
            "tempo_bpm": tempo["tempo_bpm"],
            "device": res.device_used,
            "peak_vram_mb": res.peak_vram_mb,
            "runtime_s": res.seconds,
            "notes": [note_to_dict(n) for n in res.notes],
            "fallback": getattr(res, "fallback", None),
            "warnings": list(getattr(res, "warnings", [])),
            "dropped": dict(getattr(res, "dropped", {})),
            "adapter_settings": dict(getattr(res, "settings", {})),
        }

    return Stage(
        name, STAGE_VERSION, run, settings=settings, deps=(upstream, strum_tempo.STAGE_NAME)
    )


def part_field(part: str, rec: StageRecord | None, version: str = "") -> Detected[Track]:
    """`parts.<part>` from the stage record (failed/skipped-shaped when absent)."""
    _, detector, _, stem_key = PARTS[part]
    by = Provenance(detector=detector, version=version, inputs=(f"stems.{stem_key}",))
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
        "backend": o["backend"],
        "tempo_bpm": o["tempo_bpm"],
        **({"adapter": o["adapter_settings"]} if o.get("adapter_settings") else {}),
        **({"fallback": o["fallback"]} if o.get("fallback") else {}),
        **({"warnings": o["warnings"]} if o.get("warnings") else {}),
        **({"dropped": o["dropped"]} if o.get("dropped") else {}),
    }
    track = Track(part=part, notes=[note_from_dict(n) for n in o["notes"]])
    return Detected(by=by, status="ok", value=track, seconds=o.get("runtime_s"))
