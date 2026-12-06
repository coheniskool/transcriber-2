"""`follow_tab`: align the parts of one tab file to their stems and decide what to accept (R18b design 3, 5).

One warp per file (every part at once), then per part: event matching, content metrics, the accept /
refuse rule and, for accepted parts, the merge into the detector's output.

Refusal rule (audio-only kappa, DEV-TUNED on two songs, see `FollowSettings`):
- the song is refused when the mean part kappa (over parts with >= `min_part_events` events) is below
  `min_kappa_song`;
- inside an accepted song a part is refused when its own kappa is below `min_kappa_part`, or it has fewer
  than `min_part_events` events (kappa is not meaningful on so few).
Tempo is never a reason to refuse.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.overrides.follow.dtw import Warp, joint_warp
from t2.overrides.follow.events import (
    AudioEvent,
    TabEvent,
    assign_sections,
    audio_events,
    tab_events,
    tab_sections,
)
from t2.overrides.follow.features import Layer, audio_features_with_evidence, tab_features
from t2.overrides.follow.match import Match, match_events
from t2.overrides.follow.merge import MergeResult, merge_part
from t2.overrides.follow.metrics import PartMetrics, part_metrics
from t2.overrides.follow.settings import FollowSettings
from t2.overrides.tab import TabRef
from t2.schema.events import Track

#: Cell budget of the matching DP (events x audio events) before the part is matched in pieces. The DP
#: keeps two arrays of that size (about 5 bytes a cell): 60M cells is about 300 MB.
MATCH_CELL_CAP = 60_000_000
_CHUNK_EVENTS = 1500
_CHUNK_MARGIN_S = 5.0


@dataclass(slots=True)
class PartFollow:
    part: str
    metrics: PartMetrics | None
    accepted: bool
    reason: str
    merge: MergeResult | None = None
    transposition: int = 0


@dataclass(slots=True)
class FollowResult:
    warp: Warp | None
    parts: dict[str, PartFollow]
    song_kappa: float
    accepted: bool
    reason: str


def decide(
    kappas: dict[str, float], events: dict[str, int], s: FollowSettings
) -> tuple[bool, str, dict[str, tuple[bool, str]], float]:
    """(song accepted, reason, per-part (accepted, reason), song mean kappa) from each part's audio kappa
    and event count. The rule only; no audio needed."""
    rated = [p for p in kappas if events[p] >= s.min_part_events]
    mean = float(np.mean([kappas[p] for p in rated])) if rated else 0.0
    per = {p: f"kappa {kappas[p]:.3f}" for p in kappas}
    if not rated:
        why = f"no part has {s.min_part_events} events to judge"
        return False, why, {p: (False, why) for p in kappas}, 0.0
    if mean < s.min_kappa_song:
        detail = ", ".join(f"{p} {kappas[p]:.2f}" for p in rated)
        why = (
            f"tab content does not follow this recording (mean kappa {mean:.3f} < "
            f"{s.min_kappa_song:.2f} over parts: {detail})"
        )
        return False, why, {p: (False, why) for p in kappas}, mean
    out: dict[str, tuple[bool, str]] = {}
    for p, kp in kappas.items():
        if events[p] < s.min_part_events:
            out[p] = (False, f"only {events[p]} events (< {s.min_part_events}); {per[p]}")
        elif kp < s.min_kappa_part:
            out[p] = (
                False,
                f"{per[p]} < {s.min_kappa_part:.2f}: this part does not follow the audio",
            )
        else:
            out[p] = (True, per[p])
    return True, f"mean kappa {mean:.3f} over {len(rated)} part(s)", out, mean


def match_chunked(
    tab: list[TabEvent],
    audio: list[AudioEvent],
    warp: Warp,
    evidence: np.ndarray,
    part: str,
    s: FollowSettings,
    *,
    cap: int = MATCH_CELL_CAP,
    chunk_events: int = _CHUNK_EVENTS,
) -> list[Match]:
    """`match_events`, in consecutive pieces of `chunk_events` tab events when events x audio events
    exceeds `cap` (the DP's memory is that product). Each piece sees the audio events from its first
    prediction minus a margin up to its last plus a margin, and only those after the previous piece's last
    placement, so the result stays monotonic and one-to-one. The only difference from one DP is at the
    piece borders."""
    if len(tab) * (len(audio) + 1) <= cap:
        return match_events(tab, audio, warp, evidence, part, s)
    on = np.array([a.time_s for a in audio])
    pred = np.asarray(warp(np.array([e.score_s for e in tab])), dtype=float)
    out: list[Match] = []
    floor = -np.inf  # audio time of the last placement so far
    for i0 in range(0, len(tab), chunk_events):
        sub = tab[i0 : i0 + chunk_events]
        p = pred[i0 : i0 + len(sub)]
        lo = max(float(p.min()) - _CHUNK_MARGIN_S, floor + 1e-9)
        a0 = int(np.searchsorted(on, lo))
        a1 = int(np.searchsorted(on, float(p.max()) + _CHUNK_MARGIN_S))
        got = match_events(sub, audio[a0:a1], warp, evidence, part, s)
        for m in got:
            if m.audio_index is not None:
                m = dataclasses.replace(m, audio_index=m.audio_index + a0)
                floor = max(floor, float(m.placed_s))  # type: ignore[arg-type]
            out.append(m)
    return out


def _load_stem(path: Path, s: FollowSettings) -> np.ndarray:
    from t2.overrides import align as align_mod

    return align_mod.load_mono(path, s.sr)


def _stem_onsets(y: np.ndarray, sr: int) -> np.ndarray:
    from t2.overrides import align as align_mod

    return align_mod.audio_onsets(align_mod.onset_envelope(y, sr))


def follow_tab(
    refs: dict[str, TabRef],
    stems: dict[str, Path],
    detected: dict[str, Track | None],
    s: FollowSettings | None = None,
) -> FollowResult:
    """Follow every part of one tab file. `refs`: part -> its tab track; `stems`: part -> the stem (or
    mix) audio file to follow; `detected`: part -> the detector's track for it (None when there is none).

    Returns one `PartFollow` per part in `refs`. Nothing here writes to an analysis file."""
    s = s or FollowSettings()
    events: dict[str, list[TabEvent]] = {}
    sections: dict[str, list[tuple[float, float, str]]] = {}
    for part, ref in refs.items():
        ev = tab_events(ref.track, s.cluster_s)
        sec = tab_sections(ref, ev)
        events[part], sections[part] = assign_sections(ev, sec), sec
    parts: dict[str, PartFollow] = {}
    usable = [p for p in refs if events[p] and p in stems]
    for p in refs:
        if p not in usable:
            why = "the tab part has no events" if not events[p] else "no audio for this part"
            parts[p] = PartFollow(p, None, False, why)
    if not usable:
        return FollowResult(
            None,
            parts,
            0.0,
            False,
            "nothing to follow: " + "; ".join(f"{p}: {v.reason}" for p, v in parts.items()),
        )

    # features: both sides on the hop-512 grid; every part shares the tab clock, so one tab length
    n_tab = int(np.ceil(max(e.end_s for p in usable for e in events[p]) * s.fps)) + 2
    feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    onsets: dict[str, np.ndarray] = {}
    for p in usable:
        y = _load_stem(stems[p], s)
        feats[p] = audio_features_with_evidence(y, p, s)
        onsets[p] = _stem_onsets(y, s.sr)
    warp_parts = [p for p in usable if s.warp_parts is None or p in s.warp_parts] or usable
    layers = [
        Layer(p, tab_features(events[p], p, n_tab, s), feats[p][0], feats[p][1]) for p in warp_parts
    ]
    try:
        warp = joint_warp(layers, s)
    except ValueError as e:  # too short / no feasible path
        why = f"cannot follow: {e}"
        for p in usable:
            parts[p] = PartFollow(p, None, False, why)
        return FollowResult(None, parts, 0.0, False, why)

    # a transposed recording: compare content in the recording's key (the tab's own pitches are emitted)
    shifted = {
        p: events[p]
        if warp.transposition == 0 or p == "drums"
        else [
            dataclasses.replace(e, pitches=tuple(x + warp.transposition for x in e.pitches))
            for e in events[p]
        ]
        for p in usable
    }
    metrics: dict[str, PartMetrics] = {}
    matches: dict[str, list[Match]] = {}
    aud: dict[str, list[AudioEvent]] = {}
    for p in usable:
        aud[p] = audio_events(detected.get(p), onsets[p], s.cluster_s)
        matches[p] = match_chunked(shifted[p], aud[p], warp, feats[p][2], p, s)
        metrics[p] = part_metrics(
            shifted[p], aud[p], matches[p], feats[p][2], p, s,
            detector=detected.get(p), sections=sections[p], warp=warp,
        )  # fmt: skip
    ok, reason, per, mean = decide(
        {p: metrics[p].kappa for p in usable}, {p: metrics[p].events for p in usable}, s
    )
    for p in usable:
        acc, why = per[p]
        res = PartFollow(p, metrics[p], acc, why, None, warp.transposition if p != "drums" else 0)
        if acc:
            res.merge = merge_part(
                detected.get(p), events[p], aud[p], matches[p], metrics[p], warp, s, part=p
            )
        parts[p] = res
    return FollowResult(warp, parts, mean, ok, reason)
