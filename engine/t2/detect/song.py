"""Song-level detector stages for `t2 run` (T9; SPEC F2.2, F2.3, AC7).

Four T8c `Stage`s wrap the v1 detectors copied into this package and fill the song fields
`tuning`, `key` and `chords` (ADR-008 default detectors `v1.tuning`, `v1.key`, `v1.chords.chroma`):

    detect.tuning   `nnls-chroma:tuning` via vamp (needs the `vamp` wheel and the Vamp Plugin Pack)
    detect.key      Temperley profiles on global CQT chroma
    detect.rhythm   `beat-this` beats and downbeats (GPU under the shared lock, CPU fallback)
    detect.chords   beat-aligned chroma templates + Viterbi (no vamp needed); depends on rhythm

Each stage reads the source mix (ADR-008 lists `source` as the input of all four) and returns
JSON-ready outputs for the stage cache. Any failure, expected or not, becomes a `StageError` with a
remedy, so the run records `failed` for that stage and the others still finish (AC7).

`detect.rhythm` has no `analysis.json` field of its own: `song.tempo` keeps its default detector
`strum.tempo` (T13a reconciles the two). Its beats stay in the stage outputs
(`.cache/detect.rhythm/<key>/manifest.json`, and `RunRecord.get("detect.rhythm").outputs`);
`beats_from_outputs` turns them into schema `Beat`s for T13a.
"""

import contextlib
import dataclasses
import functools
import time
from pathlib import Path
from typing import Any

import numpy as np

from t2.detect import chords_chroma, key, rhythm, tuning
from t2.jobs import Outputs, Stage, StageContext
from t2.schema.analysis import Chord, Detected, Key, Provenance, Tuning
from t2.schema.events import Beat
from t2.util.errors import StageError

STAGE_VERSION = "1"
TUNING, KEY, RHYTHM, CHORDS = "detect.tuning", "detect.key", "detect.rhythm", "detect.chords"
SONG_STAGES = (TUNING, KEY, RHYTHM, CHORDS)

#: Chroma decoder settings for real full-band mixes. v1's defaults (no-chord prior 0.80, Viterbi
#: self-transition 0.90) were tuned on synthetic chords and decode a real rock mix as all no-chord:
#: 0 chords on all three T9 songs (v1's own docs/limitations.md reports the same collapse). Against
#: Chordino as a reference these give 59% root agreement on the mix (docs/adr/009-chord-detector.md).
NO_CHORD_PRIOR = 0.6
SELF_TRANSITION = 0.55

#: Chord quality names v1 uses that the schema documents under another spelling.
_QUALITY_MAP = {"dom7": "7", "N": ""}


# -- audio ---------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=2)
def _load(path: str, mtime_ns: int) -> tuple[np.ndarray, int]:
    import librosa

    audio, sr = librosa.load(path, sr=None, mono=True)
    return audio.astype(np.float32), int(sr)


def load_mono(path: Path) -> tuple[np.ndarray, int]:
    """The source mix as mono float32 at its native rate, decoded once per process (v1 loader)."""
    return _load(str(path), path.stat().st_mtime_ns)


def _guard(name: str, remedy: str, fn: Any, *args: Any, **kw: Any) -> Any:
    """Call `fn`; turn anything but a `StageError` into one carrying `remedy` (AC7)."""
    try:
        return fn(*args, **kw)
    except StageError:
        raise
    except Exception as e:
        raise StageError(name, f"{type(e).__name__}: {str(e)[:300]}", remedy=remedy) from e


# -- stages --------------------------------------------------------------------------------------


def tuning_stage() -> Stage:
    """Global tuning offset from the `nnls-chroma:tuning` Vamp plugin."""

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        audio, sr = _guard(TUNING, "check the file decodes", load_mono, ctx.audio_path)
        est = _guard(
            TUNING,
            "check the audio is not silent; see docs/adr/009-chord-detector.md for the vamp setup",
            tuning.estimate_tuning,
            audio,
            sr,
        )
        return {
            "cents": round(est.cents, 3),
            "reference_hz": round(est.reference_hz, 4),
            "method": est.method,
            "is_reportable": est.is_reportable,
            "is_severe": est.is_severe,
            "confidence_factor": round(est.confidence_factor, 4),
        }

    return Stage(TUNING, STAGE_VERSION, run, deps=("ingest",))


def key_stage() -> Stage:
    """Global key from chroma-profile correlation."""

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        audio, sr = _guard(KEY, "check the file decodes", load_mono, ctx.audio_path)
        res = _guard(KEY, "check the audio is not silent", key.detect_key, audio, sr)
        return {"tonic": res.tonic, "mode": res.mode, "confidence": round(res.confidence, 4)}

    return Stage(KEY, STAGE_VERSION, run, deps=("ingest",))


def _cuda_available() -> bool:
    with contextlib.suppress(Exception):
        import torch

        return bool(torch.cuda.is_available())
    return False


def _rhythm_on(audio: np.ndarray, sr: int, device: str) -> "rhythm.RhythmAnalysis":
    if device != "cuda":
        return rhythm.detect_rhythm(audio, sr, device="cpu")
    import filelock

    from t2.separate import runner

    with filelock.FileLock(str(runner.gpu_lock_path())):
        return rhythm.detect_rhythm(audio, sr, device="cuda")


def rhythm_stage() -> Stage:
    """`beat-this` beats and downbeats, tempo and meter. Output feeds chords and T13a."""

    def run(ctx: StageContext, _inputs: dict[str, Outputs]) -> Outputs:
        audio, sr = _guard(RHYTHM, "check the file decodes", load_mono, ctx.audio_path)
        remedy = "run `uv run t2 doctor`; check the beat-this checkpoint downloaded, then re-run"
        device = "cuda" if _cuda_available() else "cpu"
        t0 = time.perf_counter()
        res = _guard(RHYTHM, remedy, _rhythm_on, audio, sr, device)
        if res.source != "beat-this" and device == "cuda":  # CUDA trouble: retry on the CPU
            device = "cpu"
            res = _guard(RHYTHM, remedy, _rhythm_on, audio, sr, device)
        beats = np.asarray(res.beats, dtype=float)
        down = np.asarray(res.downbeats, dtype=float)
        flags = np.zeros(len(beats), dtype=bool)
        for d in down:
            if len(beats):
                flags[int(np.argmin(np.abs(beats - d)))] = True
        conf = np.asarray(res.beat_confidences, dtype=float)
        return {
            "source": res.source,
            "device": device,
            "bpm": round(float(res.tempo), 3),
            "time_signature": list(res.time_signature),
            "time_signature_source": res.time_signature_source,
            "confidence": round(float(res.confidence), 4),
            "confidence_is_proxy": res.confidence_is_proxy,
            "meter_evidence": _plain(res.meter_evidence),
            "n_beats": len(beats),
            "n_downbeats": int(flags.sum()),
            "beats": [
                {
                    "time": round(float(t), 4),
                    "downbeat": bool(f),
                    "confidence": round(float(conf[i]), 4) if i < len(conf) else None,
                }
                for i, (t, f) in enumerate(zip(beats, flags, strict=True))
            ],
            "seconds": round(time.perf_counter() - t0, 3),
        }

    return Stage(RHYTHM, STAGE_VERSION, run, deps=("ingest",))


def decode_chroma_chords(
    audio: np.ndarray,
    sr: int,
    beats: np.ndarray | None,
    *,
    no_chord_prior: float = NO_CHORD_PRIOR,
    self_transition: float = SELF_TRANSITION,
) -> list[chords_chroma.ChordSegment]:
    """v1's chroma recognizer with the no-chord prior and Viterbi bias set for real mixes.

    Same templates, features and decoder as `chords_chroma.detect_chords_chroma`; only the two
    constants it hard-codes differ, so v1's module stays a byte-for-byte copy apart from imports.
    """
    ev = chords_chroma.chroma_evidence(audio, sr, beats=beats)
    scores = ev.scores.copy()
    scores[-1] *= no_chord_prior / chords_chroma._NO_CHORD_PRIOR  # last row is the no-chord state
    return chords_chroma.decode_evidence(
        dataclasses.replace(ev, scores=scores), self_transition=self_transition
    )


def chords_stage() -> Stage:
    """Chroma chord recognizer (Chordino is not in the default path; ADR-009), beat-aligned."""
    settings = {
        "recognizer": "chroma",
        "no_chord_prior": NO_CHORD_PRIOR,
        "self_transition": SELF_TRANSITION,
    }

    def run(ctx: StageContext, inputs: dict[str, Outputs]) -> Outputs:
        audio, sr = _guard(CHORDS, "check the file decodes", load_mono, ctx.audio_path)
        beats = np.array([b["time"] for b in inputs[RHYTHM]["beats"]], dtype=float)
        segs = _guard(
            CHORDS,
            "check the audio is long enough (a few seconds) and not silent",
            decode_chroma_chords,
            audio,
            sr,
            beats if len(beats) >= 2 else None,
        )
        return {
            "recognizer": "chroma",
            "settings": {"no_chord_prior": NO_CHORD_PRIOR, "self_transition": SELF_TRANSITION},
            "chords": [
                {
                    "start": round(s.start, 4),
                    "end": round(s.end, 4),
                    "root": s.root,
                    "quality": _QUALITY_MAP.get(s.quality, s.quality),
                    "confidence": round(float(s.confidence), 4),
                }
                for s in segs
            ],
        }

    return Stage(CHORDS, STAGE_VERSION, run, settings=settings, deps=("ingest", RHYTHM))


def song_stages() -> list[Stage]:
    """The four song-level stages, in run order."""
    return [tuning_stage(), key_stage(), rhythm_stage(), chords_stage()]


def _plain(obj: Any) -> Any:
    """JSON-ready copy (numpy scalars and arrays to Python)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# -- outputs -> schema ---------------------------------------------------------------------------


def beats_from_outputs(outputs: Outputs) -> list[Beat]:
    """`detect.rhythm` outputs as schema `Beat`s (for T13a's tempo reconciliation)."""
    return [Beat(b["time"], b["downbeat"], b["confidence"]) for b in outputs["beats"]]


def tuning_value(o: Outputs) -> Tuning:
    """Schema `Tuning` from `detect.tuning` outputs."""
    return Tuning(cents=o["cents"], reference_hz=o["reference_hz"])


def key_value(o: Outputs) -> Key:
    """Schema `Key` from `detect.key` outputs."""
    return Key(tonic=o["tonic"], mode=o["mode"])


def chords_value(o: Outputs) -> list[Chord]:
    """Schema `Chord`s from `detect.chords` outputs."""
    return [
        Chord(c["start"], c["end"], c["root"], c["quality"], None, c["confidence"])
        for c in o["chords"]
    ]


def detected(
    field: str, detector: str, rec: Any, version: str, inputs: tuple[str, ...]
) -> Detected[Any]:
    """Build one song-level `Detected` from its stage record (`None` record = stage absent).

    `field` is `tuning`, `key` or `chords`. An `ok` record carries the value and confidence; a
    `failed` or `skipped` one carries its error and remedy (AC7); a missing one stays `pending`.
    """
    by = Provenance(detector=detector, version=version, inputs=inputs)
    if rec is None:
        return Detected(by=by)
    if rec.status != "ok" or rec.outputs is None:
        status = rec.status if rec.status in ("failed", "skipped") else "failed"
        return Detected(
            by=by,
            status=status,
            error=rec.error or "stage did not run",
            remedy=rec.remedy or None,
            seconds=round(rec.seconds, 3),
        )
    o = rec.outputs
    by.settings = {"method": o["method"]} if field == "tuning" else {}
    if field == "chords":
        by.settings = {"recognizer": o["recognizer"], **o.get("settings", {})}
        value: Any = chords_value(o)
        conf = None
        if value:
            conf = round(float(np.mean([c.confidence for c in value])), 4)
    elif field == "tuning":
        value, conf = tuning_value(o), None
    else:
        value, conf = key_value(o), o["confidence"]
    return Detected(
        by=by,
        status="ok",
        value=value,
        confidence=conf,
        seconds=None if rec.hit else round(rec.seconds, 3),
    )
