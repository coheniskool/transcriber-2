"""D3: per-section tempo refit against the drum stem's onsets (R20 §3.3, R21c).

Stored drum hits are snapped to STRUM's grid, so refitting against them returns STRUM's grid
(circular). D3 instead peak-picks the drum stem's own onset envelope (the aligner's `align.onset_envelope`
and `align.audio_onsets`, CPU only) and, per section, searches BPM and phase for the grid that most
onsets sit on.

Per section: grid lines are `anchor + k * period / s` for the subdivisions `s` in `grids` (4 = 16ths,
3 = 8th-triplets, per quarter). `score` is the share of onsets within `tol_ms` of a line; `control` is
the same with the grid shifted by half a 16th (chance level). The search maximises `score - control`.
The first section's anchor is free over one beat; later anchors continue the previous section's grid
and may move by at most `max_seam_jump_ms`. A section that lands on that bound is flagged.

D3 cannot follow a tempo change inside a section; D1 (`beatmap`) can. That is the R22 comparison.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.schema.analysis import ReviewSpan
from t2.schema.events import Beat, Section, TempoChange, TempoMap

DETECTOR = "t2.tempo.refit"
VERSION = "1"
TARGET = "song.tempo"
FLAG = "tempo_disagreement"
BPM_STEP_REL = 0.0005  # 0.05 %
PHASE_STEP_S = 0.002
MIN_MARGIN = 0.2  # score - control below this is flagged as `phase`


@dataclass(frozen=True, slots=True)
class RefitSettings:
    bpm_rel: float = 0.03  # search start_bpm x [1 - r, 1 + r], step 0.05%
    tol_ms: float = 25.0  # onset counts as on-grid within this
    grids: tuple[int, ...] = (4, 3)  # 16ths and 8th-triplets per quarter
    min_onsets: int = 16  # fewer -> section inherits its neighbour's fit
    max_seam_jump_ms: float = 35.0  # phase jump allowed at a seam, else the section is flagged


@dataclass
class SectionFit:
    start: float
    end: float
    bpm: float
    phase_s: float  # time of the section's first grid beat (the TempoChange time)
    score: float  # share of onsets on-grid
    control: float  # same with the grid shifted half a 16th (chance)
    seam_jump_ms: float
    n_onsets: int


def stem_onsets(drums_stem: Path, *, sr: int = 22050) -> np.ndarray:
    """Onset times (s) of the drum stem's onset-envelope peaks (same function as the T15 aligner)."""
    from t2.overrides import align

    y = align.load_mono(Path(drums_stem), sr)
    return align.audio_onsets(align.onset_envelope(y, sr))


# -- scoring -------------------------------------------------------------------------------------


def _dist(rel: np.ndarray, step: float) -> np.ndarray:
    """Distance (s) from each value to the nearest multiple of `step`."""
    return np.abs((rel + step / 2.0) % step - step / 2.0)


def _on_grid(rel: np.ndarray, period: float, grids: Sequence[int], tol: float, shift: float = 0.0):
    """Boolean mask of onsets within `tol` of any line of any grid (shifted by `shift` s)."""
    hit = np.zeros(rel.shape, dtype=bool)
    for s in grids:
        hit |= _dist(rel - shift, period / s) <= tol
    return hit


def _score_grid(
    onsets: np.ndarray, anchors: np.ndarray, period: float, s: RefitSettings
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(score, control, tight) per candidate anchor.

    `tight` (0..1, higher = closer to the lines) only breaks ties inside the +-tol plateau, so the
    chosen phase sits at the plateau's centre rather than its first edge.
    """
    tol = s.tol_ms / 1000.0
    rel = onsets[None, :] - anchors[:, None]
    score = _on_grid(rel, period, s.grids, tol).mean(axis=1)
    control = _on_grid(rel, period, s.grids, tol, shift=period / 8.0).mean(axis=1)
    d = np.min([_dist(rel, period / g) for g in s.grids], axis=0)
    tight = 1.0 - np.minimum(d, tol).mean(axis=1) / tol
    return score, control, tight


def _start_bpm(start: TempoMap, t: float) -> float:
    if not start.tempos:
        raise ValueError("start map has no tempo")
    tempos = sorted(start.tempos, key=lambda c: c.time)
    bpm = tempos[0].bpm
    for c in tempos:
        if c.time <= t:
            bpm = c.bpm
    return bpm


def _spans(sections: Sequence[Section], end: float) -> list[tuple[float, float]]:
    """Section spans clipped to [0, end]; no sections -> one whole-song span."""
    starts = sorted({max(0.0, sec.start) for sec in sections if sec.start < end})
    if not starts:
        return [(0.0, end)]
    starts[0] = 0.0  # the first section also owns the lead-in
    return [(a, starts[i + 1] if i + 1 < len(starts) else end) for i, a in enumerate(starts)]


def _merge_sparse(
    spans: list[tuple[float, float]], onsets: np.ndarray, min_onsets: int
) -> list[tuple[float, float]]:
    """Fold spans with too few onsets into the previous span (the first into the next)."""

    def n(a: float, b: float) -> int:
        return int(np.count_nonzero((onsets >= a) & (onsets < b)))

    out = list(spans)
    i = 0
    while i < len(out) and len(out) > 1:
        a, b = out[i]
        if n(a, b) >= min_onsets:
            i += 1
            continue
        if i > 0:
            out[i - 1] = (out[i - 1][0], b)
            del out[i]
            i -= 1
        else:
            out[1] = (a, out[1][1])
            del out[0]
    return out


def refit_sections(
    onsets_s: np.ndarray,
    sections: Sequence[Section],
    start: TempoMap,
    *,
    settings: RefitSettings = RefitSettings(),  # noqa: B008 (frozen)
) -> tuple[TempoMap, list[SectionFit], list[ReviewSpan]]:
    """Refit BPM and phase per section. Returns (map, per-section fits, review spans).

    The map has one `TempoChange` per fitted section (at its first grid beat), the start map's time
    signatures, and quarter-note beats on the new grid (a beat is a downbeat when the start map has
    one within half a beat of it).
    """
    s = settings
    onsets = np.sort(np.asarray(onsets_s, dtype=np.float64))
    flags: list[ReviewSpan] = []
    if len(onsets) < s.min_onsets:
        flags.append(
            ReviewSpan(
                target=TARGET, start=0.0, end=float(onsets[-1]) if len(onsets) else 0.0,
                detector=DETECTOR, score=None, flags=(FLAG, "phase"),
                message=f"refit skipped: {len(onsets)} onsets < min_onsets {s.min_onsets}",
            )
        )  # fmt: skip
        return start, [], flags

    end = max(float(onsets[-1]), max((b.time for b in start.beats), default=0.0)) + 0.01
    spans = _merge_sparse(_spans(sections, end), onsets, s.min_onsets)
    seam = s.max_seam_jump_ms / 1000.0

    fits: list[SectionFit] = []
    prev_anchor = prev_period = 0.0
    for idx, (a, b) in enumerate(spans):
        sel = onsets[(onsets >= a) & (onsets < b)]
        bpm0 = _start_bpm(start, a)
        bpms = bpm0 * (1.0 + np.arange(-s.bpm_rel, s.bpm_rel + 1e-12, BPM_STEP_REL))
        best = None  # (margin, score, control, bpm, anchor, jump)
        for bpm in bpms:
            period = 60.0 / bpm
            if idx == 0:
                deltas = np.arange(0.0, period, PHASE_STEP_S)
                base = a
            else:
                k = round((a - prev_anchor) / prev_period)
                base = prev_anchor + k * prev_period
                deltas = np.arange(-seam, seam + 1e-9, PHASE_STEP_S)
            anchors = base + deltas
            score, control, tight = _score_grid(sel, anchors, period, s)
            j = int(np.argmax(score - control + 1e-3 * tight))
            m = float(score[j] - control[j]) + 1e-3 * float(tight[j])
            if best is None or m > best[0] + 1e-12:
                jump = 0.0 if idx == 0 else float(abs(deltas[j]))
                best = (m, float(score[j]), float(control[j]), float(bpm), float(anchors[j]), jump)
        assert best is not None
        _, score, control, bpm, anchor, jump = best
        period = 60.0 / bpm
        if idx == 0:
            # Onsets fix the phase only modulo a 16th. Pick the 16th-multiple shift that lands the
            # anchor nearest a start-map beat, so the knot is a quarter beat, not just a 16th line.
            anchor = _snap_to_beat(anchor, period, start)
        knot = anchor
        fits.append(
            SectionFit(
                start=a, end=b, bpm=bpm, phase_s=knot, score=score, control=control,
                seam_jump_ms=jump * 1000.0, n_onsets=len(sel),
            )
        )  # fmt: skip
        prev_anchor, prev_period = anchor, period
        if score - control < MIN_MARGIN:
            flags.append(
                ReviewSpan(
                    target=TARGET, start=a, end=b, detector=DETECTOR, score=max(0.0, score - control),
                    flags=(FLAG, "phase"),
                    message=f"refit: only {score:.0%} of {len(sel)} onsets on-grid "
                    f"(chance {control:.0%})",
                )
            )  # fmt: skip
        elif idx and jump >= seam - 1e-9:
            flags.append(
                ReviewSpan(
                    target=TARGET, start=a, end=b, detector=DETECTOR, score=score - control,
                    flags=(FLAG, "phase"),
                    message=f"refit: phase jump hit the {s.max_seam_jump_ms:.0f} ms seam bound",
                )
            )  # fmt: skip

    tempos = [TempoChange(time=f.phase_s, bpm=f.bpm) for f in fits]
    beats = _quarter_beats(fits, end, start)
    tm = TempoMap(
        tempos=tempos,
        time_signatures=list(start.time_signatures),
        beats=beats,
        resolution=None,
    )
    return tm, fits, flags


def _snap_to_beat(anchor: float, period: float, start: TempoMap) -> float:
    """Shift `anchor` by whole 16ths to the position nearest a start-map beat (the beat itself stays
    a guess: drum onsets cannot tell which 16th of the beat is the beat)."""
    if not start.beats:
        return anchor
    times = sorted(b.time for b in start.beats)
    j = int(np.searchsorted(times, anchor))
    near = [times[x] for x in (j - 1, j) if 0 <= x < len(times)]
    ref = min(near, key=lambda t: abs(t - anchor))
    step = period / 4.0
    return anchor + round((ref - anchor) / step) * step


def _quarter_beats(fits: list[SectionFit], end: float, start: TempoMap) -> list[Beat]:
    downs = sorted(b.time for b in start.beats if b.downbeat)
    beats: list[Beat] = []
    for i, f in enumerate(fits):
        limit = fits[i + 1].phase_s if i + 1 < len(fits) else end
        period = 60.0 / f.bpm
        n = max(0, math.ceil((limit - f.phase_s) / period - 1e-9))
        for k in range(n):
            t = f.phase_s + k * period
            is_down = False
            if downs:
                j = int(np.searchsorted(downs, t))
                near = [downs[x] for x in (j - 1, j) if 0 <= x < len(downs)]
                is_down = any(abs(d - t) <= period / 2 for d in near)
            beats.append(Beat(time=t, downbeat=is_down))
    return beats
