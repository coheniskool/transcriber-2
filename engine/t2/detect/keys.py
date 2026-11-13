"""`detect.keys` stage: keys stem -> `parts.keys` (T12; SPEC F2.2).

    detect.keys   deps: separate.htdemucs (keys = `other` stem, ADR-007), separate.htdemucs_6s (guitar
                  stem, used only by STRUM's keyboard-presence check to reject guitar leakage)

Backend `v1` (default): piano-transcriber v1's ByteDance model; `strum`: STRUM's keys charter. Both give
pitched notes with a 5-lane lane (STRUM's pitch ranges). `T2_KEYS_BACKEND` picks one; the choice is a stage
setting, so it is in the cache key.

Gate. `htdemucs` `other` on a song with no keyboard is mostly guitar, and the piano model writes notes for
it anyway. STRUM's presence check always runs and is recorded (`by.settings.keyboard_detected`), and a
song where it says no keyboard gets a `low_confidence` review span over the whole part. The check is
tuned for STRUM's own `htdemucs_6s` piano stem: on the continuous `other` stem its "near-silent" test
(`active_frac`) rejects almost every song (T12 findings), so the default gate is `off` and the notes are
kept. `T2_KEYS_GATE=strum` makes a rejected song return an empty `parts.keys` track (status `ok`,
`by.settings.gated_out` says why; the stage output keeps the withheld notes' count).

`load_adapter()` is the test-injection point (`keys_stage(adapter=...)` too).
"""

import importlib
import os
from collections.abc import Callable

from t2.detect.vocals import _failed, note_from_dict, note_to_dict
from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.schema.analysis import Detected, Provenance, ReviewSpan
from t2.schema.events import Track
from t2.transcribe.note_types import NoteResult
from t2.util.errors import StageError

STAGE_NAME = "detect.keys"
STAGE_VERSION = "1"
UPSTREAM = "separate.htdemucs"
GUITAR_UPSTREAM = "separate.htdemucs_6s"
ADAPTER_MODULE = "t2.transcribe.keys"
MISSING_REMEDY = "keys adapter not installed (T12)"
#: Mirrors `t2.transcribe.keys.ADAPTER_VERSION`; part of the cache key via settings.
ADAPTER_VERSION = "1"
DEFAULT_BACKEND = "v1"
GATES = ("strum", "off")
DEFAULT_GATE = "off"

Adapter = Callable[..., NoteResult]


def detector_name(backend: str) -> str:
    return "v1.piano" if backend == "v1" else "strum.keys"


def current_backend() -> str:
    return os.environ.get("T2_KEYS_BACKEND", DEFAULT_BACKEND).lower()


def current_gate() -> str:
    gate = os.environ.get("T2_KEYS_GATE", DEFAULT_GATE).lower()
    return gate if gate in GATES else DEFAULT_GATE


def load_adapter() -> Adapter:
    try:
        return importlib.import_module(ADAPTER_MODULE).transcribe_keys
    except (ImportError, AttributeError) as e:
        raise StageError(
            STAGE_NAME, f"{ADAPTER_MODULE} unavailable: {e}", remedy=MISSING_REMEDY
        ) from e


def keys_stage(
    adapter: Adapter | None = None, backend: str | None = None, gate: str | None = None
) -> Stage:
    backend = (backend or current_backend()).lower()
    gate = gate or current_gate()
    settings = {
        "detector": detector_name(backend),
        "backend": backend,
        "gate": gate,
        "device": "auto",
        "adapter_version": ADAPTER_VERSION,
    }

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        stem = ctx.dep_dirs[UPSTREAM] / inputs[UPSTREAM]["stems"]["keys"]["file"]
        guitar = None
        g = inputs.get(GUITAR_UPSTREAM)
        if g and "guitar" in g.get("stems", {}):
            guitar = ctx.dep_dirs[GUITAR_UPSTREAM] / g["stems"]["guitar"]["file"]
        try:
            fn = adapter or load_adapter()
            res = fn(stem, backend=backend, guitar_stem=guitar, device="auto")
        except StageError:
            raise
        except Exception as e:
            raise StageError(
                STAGE_NAME,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy=getattr(e, "remedy", "")
                or "run `t2 doctor`; check GPU memory, then re-run with --force detect.keys",
            ) from e
        presence = dict(res.settings.get("presence") or {})
        detected = presence.get("detected")
        gated = gate == "strum" and detected is False
        return {
            "backend": backend,
            "gate": gate,
            "keyboard_detected": detected,
            "gated_out": gated,
            "ungated_notes": len(res.notes),
            "device": res.device_used,
            "peak_vram_mb": res.peak_vram_mb,
            "runtime_s": res.seconds,
            "notes": [] if gated else [note_to_dict(n) for n in res.notes],
            "fallback": res.fallback,
            "warnings": list(res.warnings),
            "dropped": dict(res.dropped),
            "adapter_settings": dict(res.settings),
        }

    return Stage(
        STAGE_NAME, STAGE_VERSION, run, settings=settings, deps=(UPSTREAM, GUITAR_UPSTREAM)
    )


def keys_field(rec: StageRecord | None, version: str = "") -> Detected[Track]:
    """`parts.keys` from the stage record."""
    by = Provenance(detector="v1.piano", version=version, inputs=("stems.keys",))
    if rec is None or rec.status != "ok" or rec.outputs is None:
        return _failed(by, rec)
    o = rec.outputs
    by.detector = detector_name(o["backend"])
    by.settings = {
        "backend": o["backend"],
        "gate": o["gate"],
        "keyboard_detected": o["keyboard_detected"],
        **(
            {"gated_out": f"no keyboard detected; {o['ungated_notes']} notes withheld"}
            if o["gated_out"]
            else {}
        ),
        **({"adapter": o["adapter_settings"]} if o.get("adapter_settings") else {}),
        **({"fallback": o["fallback"]} if o.get("fallback") else {}),
        **({"warnings": o["warnings"]} if o.get("warnings") else {}),
    }
    track = Track(part="keys", notes=[note_from_dict(n) for n in o["notes"]])
    return Detected(by=by, status="ok", value=track, seconds=o.get("runtime_s"))


def keys_review(rec: StageRecord | None, duration: float | None) -> list[ReviewSpan]:
    """A whole-song `low_confidence` span when STRUM's presence check found no keyboard (F4.3 heat-map)."""
    if rec is None or rec.status != "ok" or rec.outputs is None or not duration:
        return []
    o = rec.outputs
    if o.get("keyboard_detected") is not False:
        return []
    note = "withheld by the gate" if o["gated_out"] else "kept (gate off)"
    return [
        ReviewSpan(
            target="parts.keys",
            start=0.0,
            end=float(duration),
            detector=detector_name(o["backend"]),
            score=None,
            flags=("low_confidence",),
            message=f"no keyboard detected by STRUM's presence check; {o['ungated_notes']} notes {note}",
        )
    ]
