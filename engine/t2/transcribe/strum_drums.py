"""STRUM drum adapter (T10a): drum stem -> `DrumHit`s in audio time.

Calls `BatchPipeline.transcribe_drums` from the vendored STRUM, unmodified, through `strum_loader`,
so the hits are what STRUM's published pipeline produces (V14 onsets, 5-model ensemble, Phase 3,
tom refinement, post-processing, hand caps, 32nd-note snap).

Decisions (recorded in `tasks/findings/T10a.md`):

- **Tempo source.** STRUM's own `batch_infer_hybrid.analyze_audio` on the *full mix*, exactly as
  STRUM's `process_song` does (`strum_tempo`). It gives one BPM and a phase offset; T13a later
  reconciles this grid with `beat-this`.
- **Audio time, not chart time.** STRUM shifts hits by `-phase_offset_ms` (dropping any earlier hit)
  and snaps them to a 32nd-note grid anchored at the shifted zero. We pass the phase *modulo one grid
  step*, which gives the same grid, so only hits in the first grid step (< 1/32 note) can be lost,
  then add that amount back. Output times are seconds from the start of the stem.
- **Drumsep off.** STRUM's 6-stem drumsep arbiter needs an MSST checkout and the jarredou checkpoint
  at a path on the author's machine (T2 finding 5); we pass `song_folder=None`, which skips it and
  its side-effect files. This is the main known gap against STRUM's v25 numbers.
- **Fail loudly.** STRUM catches every error and returns None or `{}` (T2 finding 4). We check the
  loaded model set, capture STRUM's log warnings, retry once on CPU after a CUDA out-of-memory, and
  raise `DrumTranscriptionError` otherwise.

Lane mapping (STRUM `DrumHit` -> `t2.schema.events.DrumHit`):

    STRUM lane, is_cymbal        schema lane          cymbal
    0 kick                       KICK (0)             None (not applicable)
    1 snare (red)                SNARE (1)            None (not applicable)
    2 hi-hat / high tom          DRUM_YELLOW (2)      is_cymbal
    3 ride / low tom             DRUM_BLUE (3)        is_cymbal
    4 crash / floor tom          DRUM_GREEN_4LANE (4) is_cymbal

Dropped from STRUM's output: `velocity` (a pass marker, 100 for model hits and 90 for rule-added
hits, not loudness), `tick` (STRUM's own 480-PPQ grid, recomputed by T17), and the tempo events'
chart-time shift.

Confidence (R23, SPEC F2.2 A2): `strum_probe.drum_probe` records V14's onset curves and the final
class probabilities during the call; a hit's confidence is onset height x its lane's class
probability. Hits STRUM's rule passes added (no recorded onset) keep `confidence=None`.
`settings["confidence"]` gives the coverage and, if the probe could not run, why.
"""

import contextlib
import importlib
import logging
import os
import time
from pathlib import Path
from typing import Any

from t2 import config, models
from t2.schema.events import DRUM_BLUE, DRUM_GREEN_4LANE, DRUM_YELLOW, KICK, SNARE, DrumHit
from t2.transcribe import strum_loader, strum_probe
from t2.transcribe.drum_types import DrumResult

DETECTOR = "strum.drums"
#: Bumped whenever the mapping or the call changes what the hits mean (cache key input).
ADAPTER_VERSION = "3"  # 3: R21e hit time is the pre-snap onset, strum_time kept; 2: confidence from strum_probe (R23)

#: The models STRUM must load for its published drum numbers (T2 finding 3 and 4).
EXPECTED_ENSEMBLE = ("V2", "V6", "V12c", "V15", "V16")

#: STRUM lane -> (schema lane, whether the cymbal flag applies).
LANE_MAP: dict[int, tuple[int, bool]] = {
    0: (KICK, False),
    1: (SNARE, False),
    2: (DRUM_YELLOW, True),
    3: (DRUM_BLUE, True),
    4: (DRUM_GREEN_4LANE, True),
}

#: STRUM's snap grid is a 32nd note: one beat / 8 (batch_pipeline.transcribe_drums).
GRID_DIVISIONS = 8

_PIPELINES: dict[str, Any] = {}  # device -> loaded STRUM BatchPipeline (models stay resident)


class DrumTranscriptionError(RuntimeError):
    """STRUM could not transcribe the stem; `remedy` says what to do."""

    def __init__(self, message: str, remedy: str):
        super().__init__(message)
        self.remedy = remedy


class _Capture(logging.Handler):
    """Collect STRUM's WARNING+ log lines (it logs and carries on instead of raising)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage().strip())


@contextlib.contextmanager
def _captured_warnings():
    handler = _Capture()
    names = (
        "batch_pipeline",
        "batch_infer_hybrid",
        "scripts.chart_postprocess",
        "chart_postprocess",
    )
    loggers = [logging.getLogger(n) for n in names]
    for lg in loggers:
        lg.addHandler(handler)
    try:
        yield handler.lines
    finally:
        for lg in loggers:
            lg.removeHandler(handler)


def _gpu_lock(device: str):
    if device != "cuda":
        return contextlib.nullcontext()
    import filelock

    from t2.separate.runner import gpu_lock_path

    config.data_root().mkdir(parents=True, exist_ok=True)
    return filelock.FileLock(str(gpu_lock_path()))


def strum_env() -> dict[str, str]:
    """`STRUM_*` environment overrides in force (they change STRUM's passes; kept for provenance)."""
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("STRUM_")}


# -- tempo -----------------------------------------------------------------------------------------


def strum_tempo(mix: Path) -> dict[str, Any]:
    """STRUM's grid-aligned tempo analysis of the full mix (CPU, librosa).

    Returns `tempo_bpm`, `phase_offset_ms` (first downbeat-aligned beat, 0..one beat),
    `tempo_events` as `[(seconds, bpm), ...]` and `source="strum.analyze_audio"`.
    """
    strum_loader.load_batch_pipeline()
    bih = importlib.import_module("batch_infer_hybrid")
    with _captured_warnings():
        info = bih.analyze_audio(Path(mix))
    events = [
        (round(e.time_ms / 1000.0, 4), float(e.tempo_bpm)) for e in info.get("tempo_events") or []
    ]
    return {
        "tempo_bpm": float(info["tempo_bpm"]),
        "phase_offset_ms": float(info.get("phase_offset_ms", 0.0)),
        "tempo_events": events,
        "source": "strum.analyze_audio",
    }


def grid_phase_ms(tempo_bpm: float, phase_offset_ms: float) -> float:
    """The phase reduced to one 32nd-note step: the same snap grid, with the fewest hits lost."""
    grid_ms = 60_000.0 / max(tempo_bpm, 1.0) / GRID_DIVISIONS
    return phase_offset_ms % grid_ms


# -- models ----------------------------------------------------------------------------------------


def _check_models(dm: dict) -> dict[str, Any]:
    """Raise unless STRUM loaded the full drum model set; return a summary for provenance."""
    if not dm or "v14" not in dm:
        raise DrumTranscriptionError(
            "STRUM did not load its drum models (it logs the cause and returns nothing)",
            remedy="run `t2 models fetch`, then `uv run pytest -m integration tests/integration/test_strum_models.py`",
        )
    summary = {
        "ensemble": [m["name"] for m in dm.get("ensemble", [])],
        "phase3": dm.get("phase3") is not None,
        "tom_refinement": dm.get("tom_refinement") is not None,
        "v14_mc_head": hasattr(dm["v14"], "multiclass_onset_detector"),
    }
    missing = [n for n in EXPECTED_ENSEMBLE if n not in summary["ensemble"]]
    absent = [k for k in ("phase3", "tom_refinement", "v14_mc_head") if not summary[k]]
    if missing or absent:
        raise DrumTranscriptionError(
            f"STRUM loaded an incomplete drum model set: missing ensemble {missing}, missing {absent}",
            remedy="run `t2 models fetch` to restore the STRUM checkpoints",
        )
    return summary


def _pipeline(device: str):
    """A STRUM BatchPipeline with drum models loaded on `device` (cached per device).

    Must be called inside `strum_workdir()`: STRUM resolves checkpoint paths against the cwd.
    """
    if device not in _PIPELINES:
        bp = strum_loader.load_batch_pipeline()
        out = models.strum_dir() / "work"
        pipe = bp.BatchPipeline(
            output_dir=out,
            include_guitar=False,
            include_bass=False,
            include_vocals=False,
            include_keys=False,
            device=device,
        )
        pipe._t2_models = _check_models(pipe.drums_models)
        _PIPELINES[device] = pipe
    return _PIPELINES[device]


def release_models() -> None:
    """Free the cached STRUM models (and their GPU memory)."""
    _PIPELINES.clear()
    with contextlib.suppress(Exception):
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# -- mapping ---------------------------------------------------------------------------------------


def map_hits(
    strum_hits,
    shift_back_ms: float,
    confidences: list[float | None] | None = None,
    onsets: list[float | None] | None = None,
) -> tuple[list[DrumHit], dict[str, int]]:
    """STRUM `DrumHit`s (chart ms) -> schema `DrumHit`s (audio seconds), sorted; plus drop counts.

    `confidences`, when given, is aligned with `strum_hits` (from `hit_confidences`). `onsets`, aligned
    the same way (from `hit_onsets`), replaces a hit's time with its pre-snap V14 onset (R21e)."""
    hits, _, dropped = map_hits_v5(strum_hits, shift_back_ms, confidences, onsets)
    return hits, dropped


def map_hits_v5(
    strum_hits,
    shift_back_ms: float,
    confidences: list[float | None] | None = None,
    onsets: list[float | None] | None = None,
) -> tuple[list[DrumHit], list[float], dict[str, int]]:
    """`map_hits` plus `strum_times`: STRUM's snapped audio time per returned hit, same order."""
    out: list[tuple[DrumHit, float]] = []
    dropped: dict[str, int] = {}
    for i, h in enumerate(strum_hits):
        lane = int(h.lane)
        if lane not in LANE_MAP:
            dropped[f"unknown_lane_{lane}"] = dropped.get(f"unknown_lane_{lane}", 0) + 1
            continue
        schema_lane, has_cymbal = LANE_MAP[lane]
        strum_t = (float(h.time_ms) + shift_back_ms) / 1000.0
        if strum_t < 0:
            dropped["negative_time"] = dropped.get("negative_time", 0) + 1
            continue
        onset = onsets[i] if onsets is not None else None
        t = strum_t if onset is None else max(0.0, float(onset))
        out.append(
            (
                DrumHit(
                    time=round(t, 4),
                    lane=schema_lane,
                    confidence=confidences[i] if confidences is not None else None,
                    cymbal=bool(h.is_cymbal) if has_cymbal else None,
                ),
                round(strum_t, 4),
            )
        )
    out.sort(key=lambda p: (p[0].time, p[0].lane))
    return [p[0] for p in out], [p[1] for p in out], dropped


def hit_onsets(
    strum_hits, shift_back_ms: float, trace, tempo_bpm: float, confidences: list[float | None]
) -> list[float | None]:
    """Pre-snap V14 onset time per STRUM hit (audio seconds), None for a rule-added hit.

    Same match as the confidence (nearest onset within `drum_tolerance_s`). A hit whose confidence is
    None (no onset, or an onset STRUM never classified) is rule-added: it keeps STRUM's time."""
    if not trace.ok:
        return [None] * len(strum_hits)
    times = [(float(h.time_ms) + shift_back_ms) / 1000.0 for h in strum_hits]
    ix = strum_probe.nearest(times, trace.onset_times_s, strum_probe.drum_tolerance_s(tempo_bpm))
    return [
        float(trace.onset_times_s[j]) if j >= 0 and confidences[k] is not None else None
        for k, j in enumerate(ix)
    ]


def onset_stats(
    hits: list[DrumHit], strum_times: list[float], onsets_used: int
) -> dict[str, object]:
    """Counts for the stage record: onset-timed hits, rule-added hits and their share (R20 3.5)."""
    n = len(hits)
    rule = n - onsets_used
    shifts = sorted(abs(h.time - s) * 1000 for h, s in zip(hits, strum_times, strict=True))
    return {
        "hits": n,
        "onset_timed": onsets_used,
        "rule_added": rule,
        "rule_added_share": round(rule / n, 4) if n else 0.0,
        "median_onset_shift_ms": round(shifts[len(shifts) // 2], 2) if shifts else 0.0,
    }


def hit_confidences(
    strum_hits, shift_back_ms: float, trace, tempo_bpm: float
) -> list[float | None]:
    """Probe confidence per STRUM hit, matched in audio time (see `strum_probe.drum_confidences`)."""
    hits = [
        ((float(h.time_ms) + shift_back_ms) / 1000.0, int(h.lane), bool(h.is_cymbal))
        for h in strum_hits
    ]
    return strum_probe.drum_confidences(hits, trace, strum_probe.drum_tolerance_s(tempo_bpm))


# -- entry point -----------------------------------------------------------------------------------


def _is_oom(lines: list[str], exc: BaseException | None) -> bool:
    text = " ".join(lines) + (str(exc) if exc else "")
    return "out of memory" in text.lower()


def _run_once(stem: Path, tempo_bpm: float, phase_ms: float, device: str):
    """One STRUM call on `device`; returns (chart or None, warnings, exc, peak_vram_mb, models, trace)."""
    import torch

    on_cuda = device == "cuda"
    exc: BaseException | None = None
    chart = None
    peak = None
    summary: dict[str, Any] = {}
    trace = strum_probe.Trace(problem="drum probe did not run")
    with _gpu_lock(device), strum_loader.strum_workdir(), _captured_warnings() as lines:
        if on_cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            pipe = _pipeline(device)
            summary = pipe._t2_models
            with strum_probe.drum_probe() as trace:
                chart = pipe.transcribe_drums(
                    Path(stem).resolve(), tempo_bpm, song_folder=None, phase_offset_ms=phase_ms
                )
        except DrumTranscriptionError:
            raise
        except Exception as e:  # noqa: BLE001 - STRUM can raise anything; classified below
            exc = e
        if on_cuda:
            peak = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return chart, list(lines), exc, peak, summary, trace


def transcribe_drums(
    stem: Path, *, tempo_bpm: float, phase_offset_ms: float, device: str = "auto"
) -> DrumResult:
    """Transcribe a drum stem with STRUM. Hits are in seconds from the start of `stem`.

    `tempo_bpm` and `phase_offset_ms` set STRUM's snap grid (use `strum_tempo` on the full mix).
    `device` is "cuda", "cpu" or "auto". A CUDA out-of-memory re-runs once on CPU (recorded in
    `fallback`). Raises `DrumTranscriptionError` when STRUM produces nothing.
    """
    import torch

    stem = Path(stem)
    if not stem.is_file():
        raise DrumTranscriptionError(f"drum stem not found: {stem}", remedy="re-run separation")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    phase_ms = grid_phase_ms(tempo_bpm, phase_offset_ms)

    started = time.perf_counter()
    fallback = None
    chart, warnings, exc, peak, summary, trace = _run_once(stem, tempo_bpm, phase_ms, device)
    if chart is None and device == "cuda" and _is_oom(warnings, exc):
        fallback = "cuda out of memory; re-ran on cpu"
        release_models()
        chart, more, exc, _, summary, trace = _run_once(stem, tempo_bpm, phase_ms, "cpu")
        warnings += more
        device = "cpu"
    seconds = round(time.perf_counter() - started, 2)

    if chart is None:
        detail = (str(exc) if exc else "") or "; ".join(warnings[-3:]) or "no output"
        raise DrumTranscriptionError(
            f"STRUM drum transcription failed: {detail[:300]}",
            remedy="check the drum stem plays; run `t2 doctor` and `t2 models fetch`",
        )
    conf = hit_confidences(chart.hits, phase_ms, trace, tempo_bpm)
    onsets = hit_onsets(chart.hits, phase_ms, trace, tempo_bpm, conf)
    hits, strum_times, dropped = map_hits_v5(
        chart.hits, shift_back_ms=phase_ms, confidences=conf, onsets=onsets
    )
    stats = onset_stats(hits, strum_times, sum(o is not None for o in onsets))
    if trace.problem:
        warnings.append(trace.problem)
    settings = {
        "tempo_bpm": round(float(tempo_bpm), 3),
        "phase_offset_ms": round(float(phase_offset_ms), 2),
        "grid_phase_ms": round(phase_ms, 3),
        "drumsep": False,
        "models": summary,
        "strum_env": strum_env(),
        "adapter_version": ADAPTER_VERSION,
        "confidence": {
            "source": "strum_probe",
            "probe_version": strum_probe.PROBE_VERSION,
            "coverage": round(strum_probe.coverage(conf), 4),
            "problem": trace.problem,
        },
    }
    return DrumResult(
        hits=hits,
        device_used=device,
        peak_vram_mb=peak,
        seconds=seconds,
        fallback=fallback,
        warnings=warnings,
        dropped=dropped,
        settings=settings,
        strum_times=strum_times,
        stats=stats,
    )
