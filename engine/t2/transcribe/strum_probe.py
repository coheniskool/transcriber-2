"""Read the probabilities STRUM's models already compute, without changing STRUM (R23, SPEC F2.2 A2).

STRUM's adapters returned `confidence=None` because STRUM drops its model outputs once it has
thresholded them. Aaron approved a patch on 2026-12-01; this is it, done as runtime wrappers so
`vendor/strum` stays byte-identical (SPEC §7, A2). The wrappers are installed only for the duration
of one adapter call and only record values: they pass every argument and return value through, so
STRUM's output is unchanged.

What is recorded:

- **Drums** (`batch_infer_hybrid`):
  - `detect_onsets_v14`: the onset-probability curves its `find_peaks` calls see (the main onset
    head, the cymbal onset head and the per-class rescue heads; all one value per V14 frame) and
    the onset times it returns. An onset's *height* is the highest of those curves within
    ±`HEIGHT_FRAMES` frames of it.
  - `build_chart`: the onset times and the final per-class probabilities (after the ensemble and
    any spectral reclassification) it receives, and `CLASS_TO_LANE`.
  - A hit's confidence = onset height × the highest probability among the classes that map to the
    hit's (lane, cymbal). Hits with no recorded onset within the tolerance were added by STRUM's
    rule passes (rescues, co-occurrence) and get no confidence.
- **Guitar/bass hybrid** (`GuitarHybridV2Charter.detect_onsets`): the onset CRNN's probability
  curve as seen by `GuitarNeuralCharter.peak_pick`, and the onset times returned. A note's
  confidence = that onset's peak height. The backend has no fret probability (`fret_probs` is
  zeros), so lane choice carries no confidence.

If STRUM's code no longer has the shape these wrappers expect, the probe records why in
`problem`, the call runs unwrapped, and confidence stays None (never a wrong number).
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: Bumped when what a confidence value means changes (part of each adapter's cache key).
PROBE_VERSION = "1"

#: An onset's height is the curve maximum within this many frames either side (V14: 11.6 ms/frame).
HEIGHT_FRAMES = 2

#: Drum hits are snapped to a 32nd-note grid after the onsets are recorded, so a hit can sit up to
#: half a grid step from its onset (31 ms at 120 BPM). Tolerance = half a step + this margin.
DRUM_MARGIN_S = 0.012
#: Guitar/bass hybrid notes are not snapped (T11); only STRUM's own onset-to-pitch snap moves them.
NOTE_TOL_S = 0.030


@dataclass
class Trace:
    """What one probed STRUM call recorded. Empty arrays when nothing was captured."""

    onset_times_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    onset_height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: drums only: onset times as `build_chart` saw them, their (N, C) class probabilities, and
    #: class index -> (STRUM lane, is_cymbal)
    class_times_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    class_probs: np.ndarray | None = None
    class_to_lane: dict[int, tuple[int, bool]] | None = None
    problem: str | None = None

    @property
    def ok(self) -> bool:
        return self.problem is None and self.onset_times_s.size > 0


# -- pure helpers (unit-tested without STRUM) --------------------------------------------------------


def peak_heights(
    curves: Sequence[np.ndarray], times_s: np.ndarray, frame_s: float, frames: int = HEIGHT_FRAMES
) -> np.ndarray:
    """For each time, the highest value of any curve within ±`frames` frames of it."""
    times_s = np.asarray(times_s, dtype=float)
    out = np.zeros(times_s.size)
    for curve in curves:
        c = np.asarray(curve, dtype=float)
        if c.size == 0:
            continue
        centre = np.rint(times_s / frame_s).astype(int)
        for d in range(-frames, frames + 1):
            idx = np.clip(centre + d, 0, c.size - 1)
            out = np.maximum(out, c[idx])
    return out


def nearest(query_s: Sequence[float], ref_s: np.ndarray, tol_s: float) -> np.ndarray:
    """Index of the nearest `ref_s` time within `tol_s` of each query, else -1. `ref_s` need not be sorted."""
    q = np.asarray(query_s, dtype=float)
    ref = np.asarray(ref_s, dtype=float)
    if ref.size == 0 or q.size == 0:
        return np.full(q.size, -1, dtype=int)
    order = np.argsort(ref, kind="stable")
    r = ref[order]
    pos = np.searchsorted(r, q)
    lo = np.clip(pos - 1, 0, r.size - 1)
    hi = np.clip(pos, 0, r.size - 1)
    pick = np.where(np.abs(q - r[lo]) <= np.abs(q - r[hi]), lo, hi)
    found = np.abs(q - r[pick]) <= tol_s + 1e-9
    return np.where(found, order[pick], -1)


def drum_tolerance_s(tempo_bpm: float) -> float:
    """Half a 32nd-note step at `tempo_bpm` plus `DRUM_MARGIN_S`."""
    step = 60.0 / max(tempo_bpm, 1.0) / 8
    return step / 2 + DRUM_MARGIN_S


def drum_confidences(
    hits: Sequence[tuple[float, int, bool]], trace: Trace, tol_s: float
) -> list[float | None]:
    """Confidence per (audio seconds, STRUM lane, is_cymbal) hit; None for rule-added hits."""
    if not trace.ok:
        return [None] * len(hits)
    times = [h[0] for h in hits]
    onset_ix = nearest(times, trace.onset_times_s, tol_s)
    have_classes = (
        trace.class_probs is not None and trace.class_to_lane and trace.class_times_s.size
    )
    class_ix = nearest(times, trace.class_times_s, tol_s) if have_classes else None
    out: list[float | None] = []
    for k, (_, lane, cym) in enumerate(hits):
        if onset_ix[k] < 0:
            out.append(None)
            continue
        height = float(trace.onset_height[onset_ix[k]])
        p_lane = 1.0
        if class_ix is not None and class_ix[k] >= 0:
            classes = [
                c
                for c, (ln, cy) in trace.class_to_lane.items()
                if ln == lane and (bool(cy) == bool(cym) or lane in (0, 1))
            ]
            if classes:
                p_lane = float(max(trace.class_probs[class_ix[k], c] for c in classes))
        elif class_ix is not None:
            out.append(None)  # onset seen, but build_chart never classified it: a rule pass made it
            continue
        out.append(round(min(1.0, max(0.0, height * p_lane)), 4))
    return out


def note_confidences(
    onsets_s: Sequence[float], trace: Trace, tol_s: float = NOTE_TOL_S
) -> list[float | None]:
    """Confidence per note onset (seconds): the onset peak height, None with no recorded onset."""
    if not trace.ok:
        return [None] * len(onsets_s)
    ix = nearest(onsets_s, trace.onset_times_s, tol_s)
    return [None if i < 0 else round(float(trace.onset_height[i]), 4) for i in ix]


def coverage(confidences: Sequence[float | None]) -> float:
    """Share of events that got a confidence (R23's done-when: ≥0.9 of model hits)."""
    return 0.0 if not confidences else sum(c is not None for c in confidences) / len(confidences)


# -- runtime wrappers ----------------------------------------------------------------------------------


@contextlib.contextmanager
def _swap(obj: Any, name: str, new: Any) -> Iterator[None]:
    old = getattr(obj, name)
    setattr(obj, name, new)
    try:
        yield
    finally:
        setattr(obj, name, old)


@contextlib.contextmanager
def drum_probe() -> Iterator[Trace]:
    """Record V14 onset curves and final class probabilities during one `transcribe_drums` call."""
    trace = Trace()
    try:
        bih = importlib.import_module("batch_infer_hybrid")
        orig_detect = bih.detect_onsets_v14
        orig_build = bih.build_chart
        orig_fp = bih.find_peaks
        frame_s = float(bih.V14_HOP) / float(bih.V14_SR)
        class_to_lane = {int(k): (int(v[0]), bool(v[1])) for k, v in bih.CLASS_TO_LANE.items()}
    except Exception as e:  # noqa: BLE001 - any change in STRUM's shape disables the probe
        trace.problem = f"drum probe unavailable: {type(e).__name__}: {e}"
        yield trace
        return

    def detect(*args: Any, **kwargs: Any):
        curves: list[np.ndarray] = []

        def fp(x, *a, **k):
            arr = np.asarray(x)
            if arr.ndim == 1:
                curves.append(np.array(arr, dtype=float))
            return orig_fp(x, *a, **k)

        bih.find_peaks = fp
        try:
            out = orig_detect(*args, **kwargs)
        finally:
            bih.find_peaks = orig_fp
        try:
            times_s = np.asarray(out[0], dtype=float) / 1000.0
            n = max((c.size for c in curves), default=0)
            same = [c for c in curves if c.size == n]
            trace.onset_times_s = times_s
            trace.onset_height = peak_heights(same, times_s, frame_s)
            if not same:
                trace.problem = "drum probe: no onset curve seen in detect_onsets_v14"
        except Exception as e:  # noqa: BLE001
            trace.problem = f"drum probe: could not read detect_onsets_v14 output: {e}"
        return out

    def build(onset_times_ms, class_probs, *args: Any, **kwargs: Any):
        if trace.class_probs is None:  # first call is the one the pipeline uses
            try:
                trace.class_times_s = np.asarray(onset_times_ms, dtype=float) / 1000.0
                trace.class_probs = np.array(class_probs, dtype=float)
                trace.class_to_lane = class_to_lane
            except Exception as e:  # noqa: BLE001
                trace.problem = f"drum probe: could not read build_chart input: {e}"
        return orig_build(onset_times_ms, class_probs, *args, **kwargs)

    with _swap(bih, "detect_onsets_v14", detect), _swap(bih, "build_chart", build):
        yield trace


@contextlib.contextmanager
def note_probe(charter: Any) -> Iterator[Trace]:
    """Record the hybrid onset CRNN's curve during one guitar/bass call on `charter`."""
    trace = Trace()
    try:
        gn = importlib.import_module("src.inference.guitar_neural")
        cls = gn.GuitarNeuralCharter
        orig_pick = cls.__dict__["peak_pick"]  # the staticmethod object, restored as is
        orig_detect = charter.detect_onsets
        pgw = importlib.import_module(type(charter).__module__).pgw
        frame_s = float(pgw.HOP_LENGTH) / float(pgw.SAMPLE_RATE)
    except Exception as e:  # noqa: BLE001
        trace.problem = f"note probe unavailable: {type(e).__name__}: {e}"
        yield trace
        return

    def detect(*args: Any, **kwargs: Any):
        curves: list[np.ndarray] = []
        raw_pick = orig_pick.__func__

        def pick(probs, *a, **k):
            curves.append(np.array(np.asarray(probs), dtype=float).ravel())
            return raw_pick(probs, *a, **k)

        cls.peak_pick = staticmethod(pick)
        try:
            times = orig_detect(*args, **kwargs)
        finally:
            cls.peak_pick = orig_pick
        try:
            t = np.asarray(times, dtype=float)
            # times = peak * frame_s - latency; the height is read at the peak frame, found from
            # the latency-free time by the ±HEIGHT_FRAMES window around (t + latency).
            lat = _latency_s(args, kwargs)
            trace.onset_times_s = np.concatenate([trace.onset_times_s, t])
            trace.onset_height = np.concatenate(
                [trace.onset_height, peak_heights(curves[-1:], t + lat, frame_s)]
            )
            if not curves:
                trace.problem = "note probe: no onset curve seen in detect_onsets"
        except Exception as e:  # noqa: BLE001
            trace.problem = f"note probe: could not read detect_onsets output: {e}"
        return times

    charter.detect_onsets = detect  # instance attribute shadows the method
    try:
        yield trace
    finally:
        with contextlib.suppress(AttributeError):
            del charter.detect_onsets


def _latency_s(args: tuple[Any, ...], kwargs: dict[str, Any]) -> float:
    """The latency `detect_onsets(audio, threshold, latency_offset_s)` subtracted: the argument when
    given, else its own default rule (`STRUM_GUITAR_LATENCY_MS`, default 25 ms added)."""
    given = kwargs.get("latency_offset_s", args[2] if len(args) > 2 else None)
    if given is not None:
        return float(given)
    import os

    return -float(os.environ.get("STRUM_GUITAR_LATENCY_MS", "25")) / 1000.0
