"""Event matching for the tempo-following aligner (R18b design section 1.6).

Each tab event is placed on at most one audio event (an onset heard in the recording), in order and
one-to-one. The warp only *predicts* where an event should be; the placed time is always an audio
event's time, never the tab's. The window around the prediction scales with the local note spacing,
so there is no fixed-ms rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from t2.overrides.follow.features import LANE_BANDS, is_drums, onset_evidence
from t2.overrides.follow.settings import FollowSettings

if TYPE_CHECKING:
    from t2.overrides.follow.dtw import Warp
    from t2.overrides.follow.events import AudioEvent, TabEvent

_DEFAULT_IOI_S = 0.5  # local spacing of a lone event


@dataclass(frozen=True, slots=True)
class Match:
    tab_index: int
    audio_index: int | None  # position in the `audio` list given to `match_events`; None = tab-only
    predicted_s: float  # the warp's prediction (audio seconds), diagnostic
    placed_s: float | None  # the audio event's time
    score: float


def expected_vector(event: TabEvent, part: str) -> np.ndarray:
    """What the tab expects an onset to look like: unit band vector (drums) or 0/1 pitch classes."""
    if is_drums(part):
        rows = [LANE_BANDS[ln] for ln in event.lanes if ln in LANE_BANDS]
        if not rows:
            return np.zeros(3)
        v = np.max(rows, axis=0)
        return v / (np.linalg.norm(v) + 1e-9)
    v = np.zeros(12)
    for p in event.pitches:
        v[p % 12] = 1.0
    return v


def similarity(event: TabEvent, profile: np.ndarray, part: str) -> float:
    """Cosine of the tab event's expected vector with the onset's evidence; 0.5 (neutral) when the
    tab event has no content to compare."""
    v = expected_vector(event, part)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return 0.5
    return float(v @ profile) / n


def _sigmas(pred: np.ndarray, s: FollowSettings) -> np.ndarray:
    """clip(sigma_frac x local IOI, sigma_min, sigma_max); the local IOI is the smaller predicted gap
    to a neighbouring event."""
    if len(pred) > 1:
        ioi = np.diff(pred)
        loc = np.minimum(np.r_[ioi, np.inf], np.r_[np.inf, ioi])
        loc = np.where(np.isfinite(loc), loc, _DEFAULT_IOI_S)
    else:
        loc = np.full(len(pred), _DEFAULT_IOI_S)
    return np.clip(s.sigma_frac * loc, s.sigma_min_s, s.sigma_max_s)


def match_events(
    tab: list[TabEvent],
    audio: list[AudioEvent],
    warp: Warp,
    evidence: np.ndarray,
    part: str,
    s: FollowSettings,
) -> list[Match]:
    """Monotonic one-to-one assignment of tab events to audio events.

    `evidence` is the array from `features.audio_features_with_evidence` (log CQT for pitched parts,
    band flux for drums); `audio` must be sorted by time (as `events.audio_events` returns it).
    Score of pairing event i with audio event j: 1 + w_content (sim - 0.5) - w_time ((t_j - pred_i)
    / sigma_i)^2, allowed only when > 0; unmatched scores 0. Maximised by a running-maximum DP over
    (event, audio event).
    """
    n, na = len(tab), len(audio)
    if n == 0:
        return []
    pred = np.asarray(warp(np.array([e.score_s for e in tab])), dtype=float)
    on = np.array([a.time_s for a in audio], dtype=float)
    out_idx = np.full(n, -1, dtype=int)
    out_score = np.zeros(n)
    if na:
        sigma = _sigmas(pred, s)
        prof: dict[int, np.ndarray] = {}
        best = np.zeros(na + 1)  # best[j + 1]: best total using audio events <= j
        took_rows: list[np.ndarray] = []
        pos_rows: list[np.ndarray] = []
        gain: dict[tuple[int, int], float] = {}
        cols = np.arange(na + 1)
        for i, ev in enumerate(tab):
            half = s.window_sigmas * sigma[i]
            a = int(np.searchsorted(on, pred[i] - half))
            b = int(np.searchsorted(on, pred[i] + half))
            val = np.full(na + 1, -np.inf)
            for j in range(a, b):
                if j not in prof:
                    prof[j] = onset_evidence(evidence, float(on[j]), part, s.fps)
                dt = (on[j] - pred[i]) / sigma[i]
                sc = 1.0 + s.w_content * (similarity(ev, prof[j], part) - 0.5) - s.w_time * dt * dt
                if sc > 0:
                    val[j + 1] = best[j] + sc
                    gain[(i, j)] = sc
            took = val > best
            comb = np.where(took, val, best)
            run = np.maximum.accumulate(comb)
            pos = np.maximum.accumulate(np.where(comb >= run, cols, -1))
            took_rows.append(took)
            pos_rows.append(pos.astype(np.int32))
            best = run
        j = na
        for i in range(n - 1, -1, -1):
            p = int(pos_rows[i][j])
            if p > 0 and took_rows[i][p]:
                out_idx[i] = p - 1
                out_score[i] = gain[(i, p - 1)]
                j = p - 1
            else:
                j = max(p, 0)
    return [
        Match(
            tab_index=e.index,
            audio_index=None if out_idx[i] < 0 else int(out_idx[i]),
            predicted_s=float(pred[i]),
            placed_s=None if out_idx[i] < 0 else float(on[out_idx[i]]),
            score=float(out_score[i]),
        )
        for i, e in enumerate(tab)
    ]
