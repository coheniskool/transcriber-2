"""`detect.vocals` stage: vocals stem -> `parts.vocals`, `parts.harm1` and `song.lyrics` (T12; SPEC F2.2).

    detect.vocals   deps: ingest (duration, tags), separate.melband_roformer (vocals stem)

Lyrics text comes first from LRCLIB (`t2.online.lrclib`: only artist, title and duration leave the PC,
and no call is made when artist or title is missing); STRUM's Whisper path supplies the word times and,
without LRCLIB text, the words. Artist and title come from the run's metadata (`meta`: a stems folder's
`song.ini`, a YouTube title) and fall back to the file's tags.

Injection points (tests run offline, with no model):

    load_adapter()    -> `transcribe_vocals` callable, looked up at call time
    lookup            -> `(artist, title, duration) -> LyricsLookup`; `vocals_stage(lookup=...)`

Outputs are JSON (events as dicts) so the T8c cache can store them, hits and misses of the lyrics
lookup included; `vocals_field`, `harmony_field` and `lyrics_field` rebuild the `Detected[...]` fields.
"""

import importlib
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from t2.jobs import Outputs, Stage, StageContext, StageRecord
from t2.online import lrclib
from t2.schema.analysis import Detected, Provenance
from t2.schema.events import Lyric, Note, NoteFlag, Span, SpanKind, Track
from t2.transcribe.vocal_types import VocalResult
from t2.util.errors import StageError

STAGE_NAME = "detect.vocals"
STAGE_VERSION = "1"
DETECTOR = "strum.vocals"
UPSTREAM = "separate.melband_roformer"
ADAPTER_MODULE = "t2.transcribe.strum_vocals"
MISSING_REMEDY = "STRUM vocals adapter not installed (T12)"
#: Mirrors `strum_vocals.ADAPTER_VERSION`; part of the cache key via settings.
ADAPTER_VERSION = "2"

Adapter = Callable[..., VocalResult]
Lookup = Callable[[str | None, str | None, float | None], lrclib.LyricsLookup]


def load_adapter() -> Adapter:
    """Import `transcribe_vocals` lazily; StageError when the module is not there."""
    try:
        return importlib.import_module(ADAPTER_MODULE).transcribe_vocals
    except (ImportError, AttributeError) as e:
        raise StageError(
            STAGE_NAME, f"{ADAPTER_MODULE} unavailable: {e}", remedy=MISSING_REMEDY
        ) from e


def note_to_dict(n: Note) -> dict[str, Any]:
    d = asdict(n)
    d["flags"] = [str(f) for f in n.flags]
    return d


def note_from_dict(d: dict[str, Any]) -> Note:
    return Note(**{**d, "flags": tuple(NoteFlag(f) for f in d.get("flags", ()))})


def span_to_dict(s: Span) -> dict[str, Any]:
    return {**asdict(s), "kind": str(s.kind)}


def span_from_dict(d: dict[str, Any]) -> Span:
    return Span(**{**d, "kind": SpanKind(d["kind"])})


def lyric_from_dict(d: dict[str, Any]) -> Lyric:
    return Lyric(**d)


def _line(lk: lrclib.LyricsLookup) -> dict[str, Any]:
    return {
        "status": lk.status,
        "synced": lk.synced,
        "lines": len(lk.lines),
        "chars": len(lk.plain),
        **({"detail": lk.detail} if lk.detail else {}),
    }


def vocals_stage(
    adapter: Adapter | None = None,
    lookup: Lookup | None = None,
    meta: dict[str, Any] | None = None,
) -> Stage:
    """Build the stage. `meta` (title/artist overrides from the input) is part of the cache key."""
    meta = {k: v for k, v in (meta or {}).items() if k in ("title", "artist") and v}
    settings = {"detector": DETECTOR, "device": "auto", "adapter_version": ADAPTER_VERSION, **meta}

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        ing = inputs["ingest"]
        stem = ctx.dep_dirs[UPSTREAM] / inputs[UPSTREAM]["stems"]["vocals"]["file"]
        artist, title = (
            meta.get("artist") or ing.get("artist"),
            meta.get("title") or ing.get("title"),
        )
        lk = (lookup or lrclib.lookup_lyrics)(artist, title, ing.get("duration"))
        try:
            fn = adapter or load_adapter()
            res = fn(stem, lyrics_text=lk.plain if lk.found else None, device="auto")
        except StageError:
            raise
        except Exception as e:
            raise StageError(
                STAGE_NAME,
                f"{type(e).__name__}: {str(e)[:300]}",
                remedy=getattr(e, "remedy", "")
                or "run `t2 doctor`; check GPU memory, then re-run with --force detect.vocals",
            ) from e
        return {
            "artist": artist,
            "title": title,
            "lookup": _line(lk),
            "lyrics_source": res.lyrics_source,
            "whisper_words": res.whisper_words,
            "device": res.device_used,
            "peak_vram_mb": res.peak_vram_mb,
            "runtime_s": res.seconds,
            "notes": [note_to_dict(n) for n in res.notes],
            "lyrics": [asdict(lyr) for lyr in res.lyrics],
            "words": [asdict(lyr) for lyr in res.words],
            "phrases": [span_to_dict(s) for s in res.phrases],
            "harmony_notes": [note_to_dict(n) for n in res.harmony_notes],
            "harmony_lyrics": [asdict(lyr) for lyr in res.harmony_lyrics],
            "harmony_phrases": [span_to_dict(s) for s in res.harmony_phrases],
            "fallback": res.fallback,
            "warnings": list(res.warnings),
            "dropped": dict(res.dropped),
            "adapter_settings": dict(res.settings),
        }

    return Stage(STAGE_NAME, STAGE_VERSION, run, settings=settings, deps=("ingest", UPSTREAM))


# -- fields --------------------------------------------------------------------------------------


def _failed(by: Provenance, rec: StageRecord | None) -> Detected[Any]:
    status = rec.status if rec and rec.status in ("failed", "skipped") else "failed"
    return Detected(
        by=by,
        status=status,
        error=(rec.error if rec else "") or "stage did not run",
        remedy=(rec.remedy if rec else "") or None,
    )


def _settings(o: dict[str, Any]) -> dict[str, Any]:
    return {
        "lyrics_source": o["lyrics_source"],
        "lrclib": o["lookup"],
        "whisper_words": o["whisper_words"],
        **({"adapter": o["adapter_settings"]} if o.get("adapter_settings") else {}),
        **({"fallback": o["fallback"]} if o.get("fallback") else {}),
        **({"warnings": o["warnings"]} if o.get("warnings") else {}),
        **({"dropped": o["dropped"]} if o.get("dropped") else {}),
    }


def vocals_field(rec: StageRecord | None, version: str = "") -> Detected[Track]:
    """`parts.vocals`: lead notes, lyric syllables (verbatim CH markers) and PHRASE spans."""
    by = Provenance(detector=DETECTOR, version=version, inputs=("stems.vocals",))
    if rec is None or rec.status != "ok" or rec.outputs is None:
        return _failed(by, rec)
    o = rec.outputs
    by.settings = _settings(o)
    track = Track(
        part="vocals",
        notes=[note_from_dict(n) for n in o["notes"]],
        lyrics=[lyric_from_dict(x) for x in o["lyrics"]],
        spans=[span_from_dict(s) for s in o["phrases"]],
    )
    return Detected(by=by, status="ok", value=track, seconds=o.get("runtime_s"))


def harmony_field(rec: StageRecord | None, version: str = "") -> Detected[Track] | None:
    """`parts.harm1` when STRUM found a harmony line; None otherwise (the part stays absent)."""
    if rec is None or rec.status != "ok" or rec.outputs is None or not rec.outputs["harmony_notes"]:
        return None
    o = rec.outputs
    by = Provenance(
        detector="strum.vocals.harmony",
        version=version,
        settings={"derived_from": "parts.vocals", "dropped": o.get("dropped", {})},
        inputs=("stems.vocals", "parts.vocals"),
    )
    track = Track(
        part="harm1",
        notes=[note_from_dict(n) for n in o["harmony_notes"]],
        lyrics=[lyric_from_dict(x) for x in o["harmony_lyrics"]],
        spans=[span_from_dict(s) for s in o["harmony_phrases"]],
    )
    return Detected(by=by, status="ok", value=track)


def lyrics_field(rec: StageRecord | None, version: str = "") -> Detected[list[Lyric]]:
    """`song.lyrics`: the aligned words, LRCLIB's text when found, else Whisper's; Whisper's times."""
    inputs = ("source", "stems.vocals")
    if rec is None or rec.status != "ok" or rec.outputs is None:
        return _failed(Provenance(detector="lrclib", version=version, inputs=inputs), rec)
    o = rec.outputs
    from_lrclib = o["lyrics_source"] == "lrclib"
    by = Provenance(
        detector="lrclib" if from_lrclib else DETECTOR,
        version=version,
        settings={**_settings(o), "timing": "strum.vocals (Whisper word times)"},
        inputs=inputs,
    )
    return Detected(by=by, status="ok", value=[lyric_from_dict(x) for x in o["words"]])
