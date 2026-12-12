"""STRUM guitar and bass adapter (T11): a guitar or bass stem -> 5-fret `Note`s in audio time.

Calls `BatchPipeline.transcribe_guitar` / `transcribe_bass` from the vendored STRUM, unmodified, through
`strum_loader`. Same pattern as `strum_drums` (T10a); decisions are recorded in `tasks/findings/T11.md`.

- **Audio time, not chart time.** `transcribe_guitar/bass` return notes at raw audio onsets. STRUM only
  shifts them by `-phase_offset_ms` and snaps them to a 32nd-note grid later, in `process_song`'s
  combined-MIDI block. We stop before that, so there is nothing to undo: output seconds are from the
  start of the stem, and `tempo_bpm` is only STRUM's fallback when it is not positive. We pass the song
  tempo anyway (the `rule` backend uses it).
- **Stems.** Guitar = the `htdemucs_6s` guitar stem, bass = the `htdemucs_ft` bass stem (ADR-007).
- **Backends** (`STRUM_GUITAR_BACKEND` / `STRUM_BASS_BACKEND`): `hybrid` (default; V2 onset CRNN +
  basic-pitch + learned fret mapper), `basicpitch`, `rule`. `neural` needs `guitar_v2_fret/best.pt`,
  which is not on HF, so it is refused. The variable is set only for the duration of the call.
- **Checkpoints.** STRUM's hybrid path defaults to `vendor/strum/checkpoints/guitar_v2/...`, which does
  not exist; we build the charter from `models.checkpoints_dir()` and put it in STRUM's charter cache.
- **Learned fret mapper.** Vendored `scripts/viterbi_fret_decode.py` is a compatibility shim pasted on
  top of the real decoder, so its second `from __future__` is a SyntaxError and STRUM always falls back
  to the rule mapper. `_install_viterbi()` registers the real decoder (the source below the shim) as
  `viterbi_fret_decode` before the call; if upstream fixes the file, it is imported as is.
- **Latency.** STRUM's hybrid onset detector adds `STRUM_GUITAR_LATENCY_MS` (default 25) to every CRNN peak
  time, guitar and bass alike, which left both late (`tasks/findings/R32.md`). We set it to `LATENCY_MS`
  (8, so onset = peak time + 8 ms) for the duration of the call, over any value in the environment, and
  record it as `latency_ms` in `settings` (None for backends that do not use it). Drums do not use this path.
- **Fail loudly.** STRUM returns None on any error and silently swaps the learned fret mapper for a rule
  mapper. We check the checkpoints first, capture STRUM's warnings (importing the hybrid module sets the
  root logger to ERROR, which would hide them), retry once on CPU after a CUDA out-of-memory, report a
  fret-mapper fallback in `settings`, and raise `NoteTranscriptionError` when STRUM returns nothing.

Mapping (STRUM `GuitarNote` / `GuitarChord` -> `t2.schema.events.Note`):

    fret 0..4              lane GREEN..ORANGE; a chord is one Note per fret, same onset
    time_ms                onset = time_ms / 1000
    duration_ms            offset = onset + duration when the duration is real, else = onset. The
                           hybrid backend writes a 100 ms placeholder unless basic-pitch heard a
                           sustain of 400 ms or more, so shorter than 400 ms means "no sustain" there;
                           other backends: longer than 100 ms
    midi_pitch             pitch (rounded) when the backend gives it, else None (hybrid: None)
    is_hopo                kind "hopo" when True; otherwise None (STRUM resolves HOPO/tap later, in
                           chart_postprocess, which we do not run), never "tap"
    velocity, is_chord     dropped: velocity is a constant 100, is_chord is implied by the shared onset
    confidence             hybrid: the onset CRNN's peak height at the note's onset, recorded by
                           `strum_probe.note_probe` (R23, SPEC F2.2 A2); None for other backends and
                           for notes with no recorded onset within 30 ms
"""

import contextlib
import importlib
import importlib.util
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

from t2 import config, models
from t2.schema.events import BLUE, GREEN, ORANGE, RED, YELLOW, Note
from t2.transcribe import strum_loader, strum_probe
from t2.transcribe.note_types import NoteResult

#: Bumped whenever the mapping or the call changes what the notes mean (cache key input).
#: 2: the learned fret mapper runs (`_install_viterbi`); 1 always fell back to the rule mapper.
ADAPTER_VERSION = "4"  # 4: latency 8 ms, not STRUM's 25 (R32); 3: confidence from strum_probe (R23)

LANES = (GREEN, RED, YELLOW, BLUE, ORANGE)
BACKENDS = ("hybrid", "basicpitch", "rule")
DEFAULT_BACKEND = "hybrid"
ENV_VARS = {"guitar": "STRUM_GUITAR_BACKEND", "bass": "STRUM_BASS_BACKEND"}
#: hybrid writes `duration_ms = 100` unless basic-pitch heard a sustain of at least this many seconds.
HYBRID_MIN_SUSTAIN_S = 0.40
PLACEHOLDER_MS = 100.0
#: Milliseconds STRUM's hybrid detector adds to each onset peak time (R32; its own default is 25).
LATENCY_MS = 8.0
LATENCY_ENV = "STRUM_GUITAR_LATENCY_MS"  # one variable for guitar and bass
#: Env vars that override the backend name behind our back (STRUM legacy flags).
LEGACY_OVERRIDES = ("STRUM_GUITAR_RULE", "STRUM_BASS_NEURAL")

_ONSET_CKPT = ("guitar_v2", "guitar_v2_onset", "best.pt")
_FRET_MAPPER = "fret_mapper_v4.pt"

_PIPELINE: dict[str, Any] = {}  # "pipe" -> BatchPipeline (cheap: loads no models until used)
_CHARTERS: dict[str, Any] = {}  # device -> GuitarHybridV2Charter (onset CRNN stays resident)


class NoteTranscriptionError(RuntimeError):
    """STRUM could not transcribe the stem; `remedy` says what to do."""

    def __init__(self, message: str, remedy: str):
        super().__init__(message)
        self.remedy = remedy


def default_backend(part: str) -> str:
    """The backend in force for `part` from the environment (STRUM's own default is `hybrid`)."""
    return os.environ.get(ENV_VARS[part], DEFAULT_BACKEND).lower()


def strum_env() -> dict[str, str]:
    """`STRUM_*` environment overrides in force (they change STRUM's passes)."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("STRUM_")}


def check_backend(part: str, backend: str) -> str:
    """Normalised backend name, or `NoteTranscriptionError` for one we cannot run."""
    backend = backend.lower()
    if backend == "neural":
        raise NoteTranscriptionError(
            f"{ENV_VARS[part]}=neural needs guitar_v2_fret/best.pt, which is not on HF",
            remedy=f"use one of {', '.join(BACKENDS)}",
        )
    if backend not in BACKENDS:
        raise NoteTranscriptionError(
            f"unknown {ENV_VARS[part]}={backend!r}", remedy=f"use one of {', '.join(BACKENDS)}"
        )
    return backend


def _check_checkpoints(backend: str) -> dict[str, str]:
    """The hybrid backend needs the onset CRNN and the learned fret mapper; return their paths."""
    if backend != "hybrid":
        return {}
    ck = models.checkpoints_dir()
    paths = {"onset": ck.joinpath(*_ONSET_CKPT), "fret_mapper": ck / _FRET_MAPPER}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise NoteTranscriptionError(
            f"STRUM guitar checkpoints missing: {', '.join(missing)}",
            remedy="run `t2 models fetch`",
        )
    return {k: str(v) for k, v in paths.items()}


# -- logging, lock ---------------------------------------------------------------------------------


class _Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage().strip())


@contextlib.contextmanager
def _captured_warnings():
    """Collect STRUM's WARNING+ lines. Their loggers get level WARNING for the duration: STRUM's
    hybrid module sets the root logger to ERROR on import, which would otherwise drop them."""
    handler = _Capture()
    names = ("batch_pipeline", "guitar_hybrid_v2", "guitar_basicpitch", "bass_basicpitch")
    loggers = [logging.getLogger(n) for n in names]
    saved = [lg.level for lg in loggers]
    for lg in loggers:
        lg.addHandler(handler)
        lg.setLevel(logging.WARNING)
    try:
        yield handler.lines
    finally:
        for lg, lv in zip(loggers, saved, strict=True):
            lg.removeHandler(handler)
            lg.setLevel(lv)


def _gpu_lock():
    """The shared GPU lock, taken for every STRUM call: it also serialises the workdir (cwd and the
    `configs` junction are process- and machine-wide)."""
    import filelock

    from t2.separate.runner import gpu_lock_path

    config.data_root().mkdir(parents=True, exist_ok=True)
    return filelock.FileLock(str(gpu_lock_path()))


@contextlib.contextmanager
def _env(name: str, value: str):
    """Set one environment variable for the duration of the block."""
    prev = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = prev


# -- STRUM objects ---------------------------------------------------------------------------------


def _import_hybrid():
    """`src.inference.guitar_hybrid_v2`, with the root log level it changes on import restored."""
    strum_loader.load_batch_pipeline()
    root = logging.getLogger()
    level = root.level
    try:
        return importlib.import_module("src.inference.guitar_hybrid_v2")
    finally:
        root.setLevel(level)


VITERBI_MODULE = "viterbi_fret_decode"
_VITERBI_MARKER = '"""Viterbi decoder for fret-subset sequences.'


def _install_viterbi(path: Path | None = None, cache_dir: Path | None = None) -> str:
    """Make `import viterbi_fret_decode` give STRUM the real decoder; return how it was loaded.

    "vendored": the file compiles as is (upstream fixed it), nothing done; "below-shim": the source
    after the shim's marker, copied to `cache_dir` (default T2_DATA/models/strum/patched) and registered
    in `sys.modules`; "unavailable: ...": neither, STRUM will use the rule mapper (reported).
    """
    mod = sys.modules.get(VITERBI_MODULE)
    if mod is not None and hasattr(mod, "viterbi_decode"):
        return getattr(mod, "_t2_loaded", "vendored")
    path = path or strum_loader.STRUM_ROOT / "scripts" / f"{VITERBI_MODULE}.py"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        return f"unavailable: {e}"
    try:
        compile(text, str(path), "exec")
        return "vendored"
    except SyntaxError:
        pass
    i = text.find(_VITERBI_MARKER)
    if i < 0:
        return "unavailable: shim marker not found"
    cache_dir = cache_dir or models.strum_dir() / "patched"
    target = cache_dir / f"{VITERBI_MODULE}.py"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.read_text(encoding="utf-8") != text[i:]:
            target.write_text(text[i:], encoding="utf-8")
        spec = importlib.util.spec_from_file_location(VITERBI_MODULE, target)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001 - any failure means "rule mapper", reported by the caller
        return f"unavailable: {type(e).__name__}: {e}"
    if not hasattr(mod, "viterbi_decode"):
        return "unavailable: no viterbi_decode below the shim"
    mod._t2_loaded = "below-shim"
    sys.modules[VITERBI_MODULE] = mod
    return "below-shim"


def _pipeline(device: str):
    if "pipe" not in _PIPELINE:
        bp = strum_loader.load_batch_pipeline()
        _PIPELINE["pipe"] = bp.BatchPipeline(
            output_dir=models.strum_dir() / "work",
            include_drums=False,
            include_guitar=True,
            include_bass=True,
            include_vocals=False,
            include_keys=False,
            device=device,
        )
    return _PIPELINE["pipe"]


def _install_charter(device: str, onset_ckpt: str) -> None:
    """Build (once per device) the hybrid charter from our checkpoint path and put it where STRUM's
    `transcribe_guitar_hybrid(device=None)` looks (`_HYBRID_CHARTER_CACHE["auto"]`)."""
    hv2 = _import_hybrid()
    if device not in _CHARTERS:
        _CHARTERS[device] = hv2.GuitarHybridV2Charter(onset_ckpt=Path(onset_ckpt), device=device)
    hv2._HYBRID_CHARTER_CACHE["auto"] = _CHARTERS[device]


def release_models() -> None:
    """Free the cached STRUM guitar models (and their GPU memory)."""
    _CHARTERS.clear()
    _PIPELINE.clear()
    with contextlib.suppress(Exception):
        hv2 = importlib.import_module("src.inference.guitar_hybrid_v2")
        hv2._HYBRID_CHARTER_CACHE.clear()
    with contextlib.suppress(Exception):
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# -- mapping ---------------------------------------------------------------------------------------


def _bump(dropped: dict[str, int], key: str, n: int = 1) -> None:
    dropped[key] = dropped.get(key, 0) + n


def _offset(onset: float, duration_ms: float, backend: str) -> float:
    if backend == "hybrid":
        real = duration_ms >= HYBRID_MIN_SUSTAIN_S * 1000.0
    else:
        real = duration_ms > PLACEHOLDER_MS
    return round(onset + duration_ms / 1000.0, 4) if real else onset


def map_chart(chart, backend: str, trace=None) -> tuple[list[Note], dict[str, int]]:
    """STRUM `GuitarChart` (notes + chords, audio ms) -> sorted schema `Note`s (audio s) + drop counts.

    With a `strum_probe.Trace`, each note gets its onset's confidence."""
    notes: list[Note] = []
    dropped: dict[str, int] = {}
    for n in chart.notes:
        fret = int(n.fret)
        if fret not in LANES:
            _bump(dropped, f"unknown_fret_{fret}")
            continue
        onset = round(max(0.0, float(n.time_ms)) / 1000.0, 4)
        pitch = getattr(n, "midi_pitch", None)
        notes.append(
            Note(
                onset=onset,
                offset=_offset(onset, float(n.duration_ms), backend),
                pitch=None if pitch is None else round(pitch),
                lane=fret,
                kind="hopo" if getattr(n, "is_hopo", False) else None,
            )
        )
        _bump(dropped, "velocity")
    for c in chart.chords:
        onset = round(max(0.0, float(c.time_ms)) / 1000.0, 4)
        for fret in sorted({int(f) for f in c.frets}):
            if fret not in LANES:
                _bump(dropped, f"unknown_fret_{fret}")
                continue
            notes.append(
                Note(onset=onset, offset=_offset(onset, float(c.duration_ms), backend), lane=fret)
            )
        _bump(dropped, "velocity")
    notes.sort(key=lambda x: (x.onset, x.lane if x.lane is not None else -1))
    if trace is not None:
        for n, c in zip(
            notes, strum_probe.note_confidences([n.onset for n in notes], trace), strict=True
        ):
            n.confidence = c
    return notes, dropped


# -- entry point -----------------------------------------------------------------------------------


def _is_oom(lines: list[str], exc: BaseException | None) -> bool:
    return "out of memory" in (" ".join(lines) + (str(exc) if exc else "")).lower()


def _run_once(part, stem, tempo_bpm, backend, device, ckpts):
    """One STRUM call on `device`; returns (chart or None, warnings, exc, peak_vram_mb, trace)."""
    import torch

    on_cuda = device == "cuda"
    exc: BaseException | None = None
    chart = None
    peak = None
    trace = strum_probe.Trace(problem=f"no probe for the {backend} backend")
    with _gpu_lock(), strum_loader.strum_workdir(), _captured_warnings() as lines:
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            if backend == "hybrid":
                _install_charter(device, ckpts["onset"])
            pipe = _pipeline(device)
            call = pipe.transcribe_guitar if part == "guitar" else pipe.transcribe_bass
            probe = (
                strum_probe.note_probe(_CHARTERS[device])
                if backend == "hybrid"
                else contextlib.nullcontext(trace)
            )
            latency = _env(LATENCY_ENV, f"{LATENCY_MS:g}")  # the probe reads it too
            with _env(ENV_VARS[part], backend), latency, probe as trace:
                chart = call(Path(stem).resolve(), tempo_bpm)
        except NoteTranscriptionError:
            raise
        except Exception as e:  # noqa: BLE001 - STRUM can raise anything; classified below
            exc = e
        if on_cuda:
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return chart, list(lines), exc, peak, trace


def transcribe(
    part: str,
    stem: Path,
    *,
    tempo_bpm: float,
    backend: str | None = None,
    device: str = "auto",
) -> NoteResult:
    """Transcribe a guitar or bass stem. Note times are seconds from the start of `stem`.

    `backend` defaults to the environment (`STRUM_GUITAR_BACKEND` / `STRUM_BASS_BACKEND`, else hybrid).
    `device` is "cuda", "cpu" or "auto"; a CUDA out-of-memory re-runs once on CPU (recorded in
    `fallback`). Raises `NoteTranscriptionError` when STRUM produces nothing.
    """
    import torch

    stem = Path(stem)
    if not stem.is_file():
        raise NoteTranscriptionError(f"{part} stem not found: {stem}", remedy="re-run separation")
    backend = check_backend(part, backend or default_backend(part))
    ckpts = _check_checkpoints(backend)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    viterbi = _install_viterbi() if backend == "hybrid" and part == "guitar" else None
    started = time.perf_counter()
    chart, warnings, exc, peak, trace, device, fallback = _run_with_fallback(
        part, stem, tempo_bpm, backend, device, ckpts
    )
    seconds = round(time.perf_counter() - started, 2)

    if chart is None:
        detail = (str(exc) if exc else "") or "; ".join(warnings[-3:]) or "no output"
        raise NoteTranscriptionError(
            f"STRUM {part} transcription failed ({backend}): {detail[:300]}",
            remedy="check the stem plays; run `t2 doctor` and `t2 models fetch`",
        )
    notes, dropped = map_chart(chart, backend, trace if backend == "hybrid" else None)
    if backend == "hybrid" and trace.problem:
        warnings.append(trace.problem)
    settings = _result_settings(part, backend, tempo_bpm, ckpts, notes, trace, warnings, viterbi)
    if not notes:
        warnings.append("STRUM returned no notes (silent stem, or no onset passed the threshold)")
    return NoteResult(
        notes=notes,
        device_used=device,
        peak_vram_mb=peak,
        seconds=seconds,
        fallback=fallback,
        warnings=warnings,
        dropped=dropped,
        settings=settings,
    )


def _run_with_fallback(part, stem, tempo_bpm, backend, device, ckpts) -> tuple:
    """`_run_once`, again on CPU after a CUDA out-of-memory.

    Returns (chart, warnings, exception, peak VRAM, trace, device used, fallback note)."""
    fallback = None
    chart, warnings, exc, peak, trace = _run_once(part, stem, tempo_bpm, backend, device, ckpts)
    if chart is None and device == "cuda" and _is_oom(warnings, exc):
        fallback = "cuda out of memory; re-ran on cpu"
        release_models()
        chart, more, exc, _, trace = _run_once(part, stem, tempo_bpm, backend, "cpu", ckpts)
        warnings += more
        device = "cpu"
    return chart, warnings, exc, peak, trace, device, fallback


def _result_settings(
    part, backend, tempo_bpm, ckpts, notes, trace, warnings, viterbi
) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "backend": backend,
        "latency_ms": LATENCY_MS if backend == "hybrid" else None,
        "tempo_bpm": round(float(tempo_bpm), 3),
        "checkpoints": ckpts,
        "strum_env": strum_env(),
        "legacy_overrides": {k: os.environ[k] for k in LEGACY_OVERRIDES if k in os.environ},
        "adapter_version": ADAPTER_VERSION,
        "confidence": {
            "source": "strum_probe" if backend == "hybrid" else None,
            "probe_version": strum_probe.PROBE_VERSION,
            "coverage": round(strum_probe.coverage([n.confidence for n in notes]), 4),
            "problem": trace.problem,
        },
    }
    if backend == "hybrid" and part == "guitar":
        fell_back = any("learned fret mapper unavailable" in w for w in warnings)
        settings["fret_mapper"] = "rule (learned mapper failed)" if fell_back else "learned"
        settings["viterbi"] = viterbi
    return settings


def transcribe_guitar(stem: Path, *, tempo_bpm: float, backend: str | None = None, device="auto"):
    """`transcribe("guitar", ...)`: the `htdemucs_6s` guitar stem -> `NoteResult`."""
    return transcribe("guitar", stem, tempo_bpm=tempo_bpm, backend=backend, device=device)


def transcribe_bass(stem: Path, *, tempo_bpm: float, backend: str | None = None, device="auto"):
    """`transcribe("bass", ...)`: the `htdemucs_ft` bass stem -> `NoteResult`."""
    return transcribe("bass", stem, tempo_bpm=tempo_bpm, backend=backend, device=device)
