"""Keys adapter (T12): a keys stem -> pitched `Note`s with a 5-lane keys lane, in audio time.

Two backends (`T2_KEYS_BACKEND`, default `v1`):

- `v1`: piano-transcriber v1's ByteDance high-resolution piano model (`piano_v1.transcribe_piano`, the
  T6 checkpoint) on the keys stem (`htdemucs` `other`, ADR-007). Gives pitch, onset, offset and velocity
  for every key press.
- `strum`: STRUM's `KeysCharter` basic-pitch path (min amplitude 0.45, notes under 50 ms dropped),
  the alternative named in the plan; the keyboard gate inside `transcribe` is bypassed (`force=True`)
  because the presence check below runs for both backends.

Lanes. STRUM's keys charter maps pitch to five lanes by fixed ranges (`KeysCharter.FIVE_LANE_RANGES`:
below C3, C3-F3, F#3-B3, C4-F4, F#4 and up). Both backends use that mapping so the 5-lane view is the
same whichever model heard the notes; `Note.pitch` keeps the real pitch for the piano output (T16).

Keyboard presence. STRUM's `detect_keyboard_presence` (RMS gate, spectral checks, guitar-leakage
rejection using the guitar stem) is run on every stem and recorded. The stage decides what to do with the
answer (`detect.keys`, gate setting). `htdemucs` `other` on a song with no keyboard is mostly guitar, and
a piano model happily writes notes for it.

Notes are seconds from the start of the stem. No confidence: neither backend gives one.
"""

import contextlib
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from t2 import config
from t2.schema.events import Note
from t2.transcribe import strum_loader
from t2.transcribe.note_types import NoteResult
from t2.transcribe.strum_guitar import NoteTranscriptionError, _captured_warnings, _gpu_lock

#: Bumped whenever the mapping or the call changes what the notes mean (cache key input).
ADAPTER_VERSION = "1"
BACKENDS = ("v1", "strum")
DEFAULT_BACKEND = "v1"
CHECKPOINT = "note_F1=0.9677_pedal_F1=0.9186.pth"
#: `KeysCharter.FIVE_LANE_RANGES` @ vendor/strum, (low, high) MIDI pitch per lane GREEN..ORANGE.
LANE_RANGES = ((0, 48), (48, 54), (54, 60), (60, 66), (66, 108))
MIN_NOTE_S = 0.05


def default_backend() -> str:
    return os.environ.get("T2_KEYS_BACKEND", DEFAULT_BACKEND).lower()


def lane_of(pitch: int) -> int:
    """5-lane keys lane (0..4) for a MIDI pitch, STRUM's ranges; out-of-range pitches go to the ends."""
    for lane, (lo, hi) in enumerate(LANE_RANGES):
        if lo <= pitch < hi:
            return lane
    return 4 if pitch >= LANE_RANGES[-1][1] else 0


def checkpoint_path() -> Path:
    return config.models_dir() / "bytedance" / CHECKPOINT


def _note(start: float, end: float, pitch: int, velocity: int | None) -> Note:
    onset = round(max(0.0, float(start)), 4)
    return Note(
        onset=onset,
        offset=round(max(onset, float(end)), 4),
        pitch=int(pitch),
        lane=lane_of(int(pitch)),
        velocity=None if velocity is None else int(min(max(velocity, 1), 127)),
    )


def notes_from_midi(path: Path) -> list[Note]:
    """Pitched notes of the MIDI file `transcribe_piano` wrote (pedal events ignored)."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [
        _note(n.start, n.end, n.pitch, n.velocity)
        for inst in midi.instruments
        if not inst.is_drum
        for n in inst.notes
    ]
    notes.sort(key=lambda n: (n.onset, n.pitch or 0))
    return notes


# -- presence --------------------------------------------------------------------------------------


def _charter(threshold: float = 0.7):
    strum_loader.load_batch_pipeline()
    import keys_charter

    return keys_charter.KeysCharter(detection_threshold=threshold)


def _jsonable(d: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, np.generic):
            v = v.item()
        out[str(k)] = v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
    return out


def keyboard_presence(stem: Path, guitar_stem: Path | None = None) -> dict[str, Any]:
    """STRUM's keyboard-presence check: `{detected, confidence, details}` (CPU, no GPU lock)."""
    ch = _charter()
    with strum_loader.strum_workdir(), _captured_warnings():
        has, conf, details = ch.detect_keyboard_presence(
            str(stem), guitar_stem_path=str(guitar_stem) if guitar_stem else None
        )
    return {
        "detected": bool(has),
        "confidence": round(float(conf), 4),
        "details": _jsonable(details),
    }


# -- backends --------------------------------------------------------------------------------------


def _transcribe_v1(stem: Path, device: str) -> tuple[list[Note], float | None, dict]:
    import contextlib as _cl

    import librosa
    import torch

    from t2.transcribe.piano_v1 import transcribe_piano

    ckpt = checkpoint_path()
    if not ckpt.is_file():
        raise NoteTranscriptionError(
            f"ByteDance piano checkpoint missing: {ckpt}",
            remedy="place the checkpoint under T2_DATA/models/bytedance (T6 findings)",
        )
    audio, sr = librosa.load(str(stem), sr=None, mono=True)
    peak = None
    with tempfile.TemporaryDirectory() as tmp:
        midi = Path(tmp) / "keys.mid"
        with _gpu_lock():
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            # the library prints progress on stdout, which is reserved for JSON lines
            with _cl.redirect_stdout(sys.stderr):
                transcribe_piano(
                    audio, int(sr), midi, device=device, keep_pedal=False, checkpoint_path=ckpt
                )
            if device == "cuda":
                peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        notes = notes_from_midi(midi)
    return notes, peak, {"checkpoint": CHECKPOINT, "transcriber": "bytedance"}


def _transcribe_strum(stem: Path, guitar_stem: Path | None) -> tuple[list[Note], list[str]]:
    ch = _charter()
    with _gpu_lock(), strum_loader.strum_workdir(), _captured_warnings() as lines:
        raw, _details = ch.transcribe(str(stem), force=True, guitar_stem=None)
    notes = [
        _note(k.start_time, k.end_time, k.midi_pitch, k.velocity)
        for k in (raw or [])
        if k.end_time - k.start_time >= MIN_NOTE_S
    ]
    notes.sort(key=lambda n: (n.onset, n.pitch or 0))
    return notes, list(lines)


# -- entry point -----------------------------------------------------------------------------------


def transcribe_keys(
    stem: Path,
    *,
    backend: str | None = None,
    guitar_stem: Path | None = None,
    device: str = "auto",
) -> NoteResult:
    """Transcribe a keys stem. Returns a `NoteResult`; `settings["presence"]` holds the keyboard check."""
    import torch

    stem = Path(stem)
    if not stem.is_file():
        raise NoteTranscriptionError(f"keys stem not found: {stem}", remedy="re-run separation")
    backend = (backend or default_backend()).lower()
    if backend not in BACKENDS:
        raise NoteTranscriptionError(
            f"unknown keys backend {backend!r}", remedy=f"use one of {', '.join(BACKENDS)}"
        )
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    warnings: list[str] = []
    fallback = None
    peak = None
    settings: dict[str, Any] = {"backend": backend, "adapter_version": ADAPTER_VERSION}
    t_presence = time.perf_counter()
    try:
        settings["presence"] = keyboard_presence(stem, guitar_stem)
    except Exception as e:  # noqa: BLE001 - the check is advice; the transcription still runs
        settings["presence"] = {"detected": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        warnings.append(f"keyboard presence check failed: {e}")
    settings["presence_seconds"] = round(time.perf_counter() - t_presence, 2)
    t_notes = time.perf_counter()
    try:
        if backend == "v1":
            try:
                notes, peak, extra = _transcribe_v1(stem, device)
            except NoteTranscriptionError:
                raise
            except Exception as e:
                if device != "cuda" or "out of memory" not in str(e).lower():
                    raise
                fallback = "cuda out of memory; re-ran on cpu"
                with contextlib.suppress(Exception):
                    torch.cuda.empty_cache()
                device = "cpu"
                notes, peak, extra = _transcribe_v1(stem, device)
            settings.update(extra)
        else:
            device = "cpu"
            notes, lines = _transcribe_strum(stem, guitar_stem)
            warnings += lines
            settings["transcriber"] = "strum.keys_charter(basic-pitch)"
    except NoteTranscriptionError:
        raise
    except Exception as e:
        raise NoteTranscriptionError(
            f"keys transcription failed ({backend}): {type(e).__name__}: {str(e)[:300]}",
            remedy="check the keys stem plays and the GPU has memory; run `t2 doctor`",
        ) from e
    settings["transcribe_seconds"] = round(time.perf_counter() - t_notes, 2)
    if not notes:
        warnings.append("no keys notes (silent stem, or nothing passed the model's thresholds)")
    return NoteResult(
        notes=notes,
        device_used=device,
        peak_vram_mb=peak,
        seconds=round(time.perf_counter() - started, 2),
        fallback=fallback,
        warnings=warnings,
        dropped={},
        settings=settings,
    )
