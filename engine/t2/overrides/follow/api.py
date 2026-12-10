"""`follow_tab`: align the parts of one tab file to their stems and decide what to accept (R18b design 3, 5).

One warp per file (every part at once), then per part: event matching, content metrics, the accept /
refuse rule and, for accepted parts, the merge into the detector's output.

Refusal rule (audio-only kappa, DEV-TUNED, see `FollowSettings`; null test added in R18b-null):
- the song is refused when the mean part kappa (over parts with >= `min_part_events` events) is below
  `min_kappa_song`, or does not beat the 95th percentile of the null song means by `null_margin`;
- inside an accepted song a part is refused when its own kappa is below `min_kappa_part`, does not beat
  its own null by `null_margin`, or it has fewer than `min_part_events` events (kappa is not meaningful
  on so few).
The null (`null.py`): `null_k` seeded alignments of permuted-content tabs and of circularly shifted audio,
scored by the same pipeline. Audio-only kappa alone is selection-biased and accepts wrong-lane tabs and
noise. Tempo is never a reason to refuse.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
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
from t2.overrides.follow.features import (
    Layer,
    audible_window,
    audio_features_with_evidence,
    tab_features,
    tab_lead_in,
)
from t2.overrides.follow.match import Match, match_events
from t2.overrides.follow.merge import MergeResult, merge_part
from t2.overrides.follow.metrics import (
    NullStats,
    PartMetrics,
    audio_kappa,
    null_stats,
    part_metrics,
)
from t2.overrides.follow.null import null_kappas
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
    song_null: NullStats | None = None


def decide(
    kappas: dict[str, float],
    events: dict[str, int],
    s: FollowSettings,
    nulls: dict[str, NullStats] | None = None,
    song_null: NullStats | None = None,
) -> tuple[bool, str, dict[str, tuple[bool, str]], float]:
    """(song accepted, reason, per-part (accepted, reason), song mean kappa) from each part's audio kappa
    and event count, and, when given, each part's and the song's `NullStats`. The rule only; no audio
    needed. `nulls=None` is the old kappa-only rule."""
    nulls = nulls or {}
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
    if song_null is not None and song_null.excess < s.null_margin:
        why = (
            f"tab content does not beat chance alignments of this recording (mean kappa {mean:.3f}; "
            f"null p95 {song_null.p95:.3f}, z {song_null.z:.1f}; needs +{s.null_margin:.2f} over p95)"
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
        elif p in nulls and nulls[p].excess < s.null_margin:
            ns = nulls[p]
            out[p] = (
                False,
                (
                    f"{per[p]} does not beat its null (p95 {ns.p95:.3f}, z {ns.z:.1f}; needs "
                    f"+{s.null_margin:.2f} over p95): this part does not follow the audio"
                ),
            )
        else:
            z = f", z {nulls[p].z:.1f}" if p in nulls else ""
            out[p] = (True, per[p] + z)
    z = f", song z {song_null.z:.1f}" if song_null is not None else ""
    return True, f"mean kappa {mean:.3f} over {len(rated)} part(s){z}", out, mean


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


def _attach_nulls(
    usable, rated, events, aud, feats, shifted, warp, warp_parts, n_tab, metrics, s, trim
) -> NullStats | None:
    """Run the null alignments, set `metrics[p].null` for every part, return the song-level NullStats
    (real mean kappa over `rated` parts against the null's per-replicate means). The null reuses the
    cached audio features and events; only the tab side and the matching are redone per replicate."""

    def rewarp(perm):
        shift_tab, fa, fb, untrim = trim
        layers = [
            Layer(
                p,
                tab_features(shift_tab(perm[p]), p, n_tab, s),
                feats[p][0][:, fa:fb],
                feats[p][1][fa:fb],
            )
            for p in warp_parts
        ]
        try:
            return untrim(joint_warp(layers, s, coarse_only=s.null_coarse_only))
        except ValueError:
            return None

    got = null_kappas(
        usable,
        events,
        aud,
        {p: feats[p][2] for p in usable},
        warp,
        rewarp,
        lambda tab, a, w, ev, p: match_chunked(tab, a, w, ev, p, s),
        lambda tab, a, m, ev, p: audio_kappa(tab, a, m, ev, p, s),
        s,
    )
    for p in usable:
        if got[p]:
            metrics[p].null = null_stats(metrics[p].kappa, got[p], s)
    if not rated or any(not got[p] for p in rated):
        return None
    real = float(np.mean([metrics[p].kappa for p in rated]))
    kinds = set.intersection(*(set(got[p]) for p in rated))
    # per kind, the mean over parts of each replicate (all parts share the replicates of a kind)
    song = {k: np.mean([got[p][k] for p in rated], axis=0) for k in kinds}
    return null_stats(real, song, s) if song else None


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
    events, sections = _tab_side(refs, s)
    usable = [p for p in refs if events[p] and p in stems]
    parts = _unusable(refs, events, usable)
    if not usable:
        return FollowResult(
            None,
            parts,
            0.0,
            False,
            "nothing to follow: " + "; ".join(f"{p}: {v.reason}" for p, v in parts.items()),
        )

    # features: both sides on the hop-512 grid. The silence-aware start (R18c) cuts the stems' leading and
    # trailing silence and the tab's leading gap before the DTW: `t0` score seconds off the tab front,
    # fine frames [fa, fb) of the audio kept. The warp is fitted on the trimmed grids and mapped back, so
    # every later step (matching, nulls, merge) works on original times only.
    feats, onsets, fa, fb = _audio_side(usable, stems, s)
    t0 = tab_lead_in([e for p in usable for e in events[p]], s)
    n_tab = int(np.ceil((max(e.end_s for p in usable for e in events[p]) - t0) * s.fps)) + 2
    shifted_by_t0, untrim = _trim_maps(t0, fa, s)

    warp_parts = [p for p in usable if s.warp_parts is None or p in s.warp_parts] or usable
    layers = [
        Layer(
            p,
            tab_features(shifted_by_t0(events[p]), p, n_tab, s),
            feats[p][0][:, fa:fb],
            feats[p][1][fa:fb],
        )
        for p in warp_parts
    ]
    try:
        warp = untrim(joint_warp(layers, s))
    except ValueError as e:  # too short / no feasible path
        why = f"cannot follow: {e}"
        for p in usable:
            parts[p] = PartFollow(p, None, False, why)
        return FollowResult(None, parts, 0.0, False, why)

    shifted = _transposed(events, usable, warp)
    aud, matches, metrics = _score_parts(
        usable, shifted, detected, onsets, feats, sections, warp, s
    )
    song_null = None
    if s.null_k > 0:
        rated = [p for p in usable if metrics[p].events >= s.min_part_events]
        song_null = _attach_nulls(
            usable, rated, events, aud, feats, shifted, warp, warp_parts, n_tab, metrics, s,
            (shifted_by_t0, fa, fb, untrim),
        )  # fmt: skip
    ok, reason, per, mean = _decide_parts(usable, metrics, s, song_null)
    for p in usable:
        acc, why = per[p]
        transposition = warp.transposition if p != "drums" else 0
        parts[p] = PartFollow(p, metrics[p], acc, why, None, transposition)
        if acc:
            parts[p].merge = merge_part(
                detected.get(p), events[p], aud[p], matches[p], metrics[p], warp, s, part=p
            )
    return FollowResult(warp, parts, mean, ok, reason, song_null)


def _decide_parts(
    usable: list[str],
    metrics: dict[str, PartMetrics],
    s: FollowSettings,
    song_null: NullStats | None,
) -> tuple[bool, str, dict[str, tuple[bool, str]], float]:
    return decide(
        {p: metrics[p].kappa for p in usable},
        {p: metrics[p].events for p in usable},
        s,
        {p: metrics[p].null for p in usable if metrics[p].null is not None},  # type: ignore[misc]
        song_null,
    )


def _score_parts(
    usable: list[str],
    shifted: dict[str, list[TabEvent]],
    detected: dict[str, Track | None],
    onsets: dict[str, np.ndarray],
    feats: dict,
    sections: dict[str, list[tuple[float, float, str]]],
    warp: Warp,
    s: FollowSettings,
) -> tuple[dict[str, list[AudioEvent]], dict[str, list[Match]], dict[str, PartMetrics]]:
    # audio events, matches and metrics of every followed part
    aud: dict[str, list[AudioEvent]] = {}
    matches: dict[str, list[Match]] = {}
    metrics: dict[str, PartMetrics] = {}
    for p in usable:
        aud[p] = audio_events(detected.get(p), onsets[p], s.cluster_s)
        matches[p] = match_chunked(shifted[p], aud[p], warp, feats[p][2], p, s)
        metrics[p] = part_metrics(
            shifted[p], aud[p], matches[p], feats[p][2], p, s,
            detector=detected.get(p), sections=sections[p], warp=warp,
        )  # fmt: skip
    return aud, matches, metrics


def _unusable(
    refs: dict[str, TabRef], events: dict[str, list[TabEvent]], usable: list[str]
) -> dict[str, PartFollow]:
    """The refusals for the parts that cannot be followed at all."""
    parts: dict[str, PartFollow] = {}
    for p in refs:
        if p not in usable:
            why = "the tab part has no events" if not events[p] else "no audio for this part"
            parts[p] = PartFollow(p, None, False, why)
    return parts


def _tab_side(
    refs: dict[str, TabRef], s: FollowSettings
) -> tuple[dict[str, list[TabEvent]], dict[str, list[tuple[float, float, str]]]]:
    """Events (with their section ids) and sections per part."""
    events: dict[str, list[TabEvent]] = {}
    sections: dict[str, list[tuple[float, float, str]]] = {}
    for part, ref in refs.items():
        ev = tab_events(ref.track, s.cluster_s)
        sec = tab_sections(ref, ev)
        events[part], sections[part] = assign_sections(ev, sec), sec
    return events, sections


def _audio_side(
    usable: list[str], stems: dict[str, Path], s: FollowSettings
) -> tuple[dict, dict[str, np.ndarray], int, int]:
    """Features and onsets per part, and the audible frame window [fa, fb) of the shared clock."""
    feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    onsets: dict[str, np.ndarray] = {}
    wins: list[tuple[int, int]] = []
    for p in usable:
        y = _load_stem(stems[p], s)
        feats[p] = audio_features_with_evidence(y, p, s)
        onsets[p] = _stem_onsets(y, s.sr)
        wins.append(audible_window(y, s))
    n_aud = min(f[0].shape[1] for f in feats.values())
    fa = min(a for a, _ in wins)  # union over the stems: one audio clock
    fb = min(max(b for _, b in wins), n_aud)
    if fb - fa < 2 * s.coarse:
        fa, fb = 0, n_aud
    return feats, onsets, fa, fb


def _trim_maps(t0: float, fa: int, s: FollowSettings) -> tuple[Callable, Callable]:
    """(tab events -> trimmed score time, warp on the trimmed grids -> original times)."""

    def shifted_by_t0(evs: list[TabEvent]) -> list[TabEvent]:
        if t0 == 0.0:
            return evs
        return [dataclasses.replace(e, score_s=e.score_s - t0, end_s=e.end_s - t0) for e in evs]

    def untrim(w: Warp) -> Warp:
        if t0 == 0.0 and fa == 0:
            return w
        return Warp(w.tab_s + t0, w.audio_s + fa / s.fps, w.transposition)

    return shifted_by_t0, untrim


def _transposed(
    events: dict[str, list[TabEvent]], usable: list[str], warp: Warp
) -> dict[str, list[TabEvent]]:
    """A transposed recording: compare content in the recording's key (the tab's own pitches are
    still the ones emitted)."""
    return {
        p: events[p]
        if warp.transposition == 0 or p == "drums"
        else [
            dataclasses.replace(e, pitches=tuple(x + warp.transposition for x in e.pitches))
            for e in events[p]
        ]
        for p in usable
    }
