"""Merge a followed tab into the detector's output (R18b design section 4).

The tab says *which* notes and lanes; the audio says *when*. Every emitted time is an audio event's time
(the detector's first, else a stem-envelope onset), never a tab time and never a warped tab time.

| event class                              | inside a covered section | elsewhere        |
|------------------------------------------|--------------------------|------------------|
| matched (tab event with an audio event)  | emitted at the audio time, tab content | same |
| tab-only (no audio event)                | not emitted (`tab_only="drop"`)        | same |
| audio-only detector event                | dropped (`audio_only="drop"`)          | kept unchanged |

"Inside a covered section" is on the audio side: the stretch between the first and the last placed event of
a section that `part_metrics` calls covered. Detector events that carry no pitch (5-fret gems) are not
events to the follower and always stay.

Gap: `t2` has no pitch-to-five-fret-lane mapping. A matched pitched event keeps the detector's lane only when
the detector event has as many notes as the tab event; otherwise the lane is None and the pitch is set.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from t2.overrides.follow.events import _cluster
from t2.overrides.follow.settings import FollowSettings
from t2.schema.analysis import ReviewSpan
from t2.schema.events import DrumHit, Note, Track

if TYPE_CHECKING:
    from t2.overrides.follow.dtw import Warp
    from t2.overrides.follow.events import AudioEvent, TabEvent
    from t2.overrides.follow.match import Match
    from t2.overrides.follow.metrics import PartMetrics

DETECTOR = "override.follow"
_MIN_NOTE_S = 0.05


@dataclass(slots=True)
class MergeResult:
    track: Track
    matched: int
    tab_only: int
    audio_only_kept: int
    audio_only_dropped: int
    spans: list[ReviewSpan] = field(default_factory=list)


def _detector_clusters(detected: Track | None, cluster_s: float) -> list[list]:
    """The detector's hits (drums) or pitched notes grouped exactly as `events.audio_events` groups
    them, so cluster k here is `AudioEvent.detector_index == k`."""
    if detected is None:
        return []
    if detected.hits:
        hits = sorted(detected.hits, key=lambda h: h.time)
        return [[hits[i] for i in g] for g in _cluster([h.time for h in hits], cluster_s)]
    notes = sorted((n for n in detected.notes if n.pitch is not None), key=lambda n: n.onset)
    return [[notes[i] for i in g] for g in _cluster([n.onset for n in notes], cluster_s)]


def covered_audio_spans(
    tab: list[TabEvent], matches: list[Match], metrics: PartMetrics
) -> list[tuple[float, float, str]]:
    """(first placed, last placed, label) per covered section: where the tab speaks, in audio time."""
    placed = np.array([np.nan if m.placed_s is None else m.placed_s for m in matches])
    sec_of = _section_index(tab, metrics)
    k = np.array([sec_of[e.index] for e in tab])
    out = []
    for q, sec in enumerate(metrics.sections):
        if not sec.covered:
            continue
        p = placed[(k == q) & ~np.isnan(placed)]
        if len(p):
            out.append((float(p.min()), float(p.max()), sec.label))
    return out


def merge_part(
    detected: Track | None,
    tab: list[TabEvent],
    audio: list[AudioEvent],
    matches: list[Match],
    metrics: PartMetrics,
    warp: Warp,
    s: FollowSettings,
    *,
    part: str | None = None,
) -> MergeResult:
    """The part's new track and what happened to every class of event (see the module docstring)."""
    part = part or (detected.part if detected is not None else metrics.part)
    clusters = _detector_clusters(detected, s.cluster_s)
    drums = bool(detected.hits) if detected is not None else part == "drums"
    out_hits: list[DrumHit] = []
    out_notes: list[Note] = []
    used_clusters: set[int] = set()
    matched = tab_only = 0
    tab_only_spans: dict[int, tuple[float, float]] = {}
    sec_of = _section_index(tab, metrics)

    for ev, m in zip(tab, matches, strict=True):
        if m.audio_index is None:
            tab_only += 1
            lo, hi = tab_only_spans.get(sec_of[ev.index], (np.inf, -np.inf))
            tab_only_spans[sec_of[ev.index]] = (min(lo, m.predicted_s), max(hi, m.predicted_s))
            if s.tab_only == "emit_flagged":  # opt-in: at the warp's prediction, confidence 0
                _emit(ev, m.predicted_s, None, drums, 0.0, out_hits, out_notes, warp)
            continue
        matched += 1
        ae = audio[m.audio_index]
        group = None
        if ae.source == "detector" and ae.detector_index is not None:
            used_clusters.add(ae.detector_index)
            if ae.detector_index < len(clusters):
                group = clusters[ae.detector_index]
        _emit(ev, ae.time_s, group, drums, None, out_hits, out_notes, warp)

    # detector events the tab did not claim: dropped inside covered spans, kept elsewhere
    covered = covered_audio_spans(tab, matches, metrics)
    kept = dropped = 0
    not_in_tab: dict[str, tuple[float, float]] = {}
    for k, group in enumerate(clusters):
        if k in used_clusters:
            continue
        t0 = float(group[0].time if drums else group[0].onset)
        label = next((lab for a, b, lab in covered if a <= t0 <= b), None)
        if label is not None:
            lo, hi = not_in_tab.get(label, (np.inf, -np.inf))
            not_in_tab[label] = (min(lo, t0), max(hi, t0))
        if label is not None and s.audio_only == "drop":
            dropped += 1
            continue
        kept += 1
        (out_hits if drums else out_notes).extend(group)
    if detected is not None:  # events the follower never saw (no pitch) stay as they were
        out_notes.extend(n for n in detected.notes if n.pitch is None)

    out_hits.sort(key=lambda h: h.time)
    out_notes.sort(key=lambda n: n.onset)
    base = detected if detected is not None else Track(part=part)  # type: ignore[arg-type]
    track = dataclasses.replace(
        base,
        difficulty=None,
        hits=out_hits,
        notes=out_notes,
        settings={**base.settings, "reference_difficulty": "expert"},
    )
    spans = _spans(part, metrics, tab_only_spans, not_in_tab, s)
    return MergeResult(track, matched, tab_only, kept, dropped, spans)


def _section_index(tab: list[TabEvent], metrics: PartMetrics) -> dict[int, int]:
    """Event index -> index into `metrics.sections` (0 when the part has none)."""
    if not metrics.sections:
        return {e.index: 0 for e in tab}
    starts = np.array([sec.score_start_s for sec in metrics.sections])
    k = np.clip(
        np.searchsorted(starts, [e.score_s for e in tab], side="right") - 1,
        0,
        len(starts) - 1,
    )
    return {e.index: int(q) for e, q in zip(tab, k, strict=True)}


def _emit(
    ev: TabEvent,
    t: float,
    group: list | None,
    drums: bool,
    confidence: float | None,
    hits: list[DrumHit],
    notes: list[Note],
    warp: Warp,
) -> None:
    """One tab event at audio time `t`, content from the tab, velocity/confidence/lane from the
    detector's events in `group` when there is one."""
    if drums or ev.lanes:
        by_lane = {h.lane: h for h in (group or [])}
        for i, lane in enumerate(ev.lanes):
            det = by_lane.get(lane)
            vel = det.velocity if det is not None and det.velocity is not None else ev.velocity
            conf = confidence if confidence is not None else (det.confidence if det else None)
            cym = ev.cymbal[i] if i < len(ev.cymbal) else None
            hits.append(
                DrumHit(time=float(t), lane=lane, velocity=vel, confidence=conf, cymbal=cym)
            )
        return
    end = t + max(float(warp(np.array([ev.end_s]))[0] - warp(np.array([ev.score_s]))[0]), 0.0)
    pitches = sorted(ev.pitches)
    det_notes = sorted(group or [], key=lambda n: n.pitch if n.pitch is not None else -1)
    same_count = len(det_notes) == len(pitches)
    for i, p in enumerate(pitches):
        det = det_notes[i] if same_count else None
        off = det.offset if det is not None else max(end, t + _MIN_NOTE_S)
        notes.append(
            Note(
                onset=float(t),
                offset=float(max(off, t)),
                pitch=int(p),
                lane=det.lane if det is not None else None,
                velocity=det.velocity
                if det is not None and det.velocity is not None
                else ev.velocity,
                confidence=confidence
                if confidence is not None
                else (det.confidence if det else None),
            )
        )


def _spans(
    part: str,
    metrics: PartMetrics,
    tab_only_spans: dict[int, tuple[float, float]],
    not_in_tab: dict[str, tuple[float, float]],
    s: FollowSettings,
) -> list[ReviewSpan]:
    out: list[ReviewSpan] = []
    for q, (lo, hi) in sorted(tab_only_spans.items()):
        label = metrics.sections[q].label if q < len(metrics.sections) else "part"
        out.append(
            ReviewSpan(
                target=f"parts.{part}",
                start=float(lo),
                end=float(hi),
                detector=DETECTOR,
                flags=("tab_not_heard",),
                message=f"tab events of {label!r} with no onset in the recording were not emitted",
            )
        )
    for label, (lo, hi) in sorted(not_in_tab.items(), key=lambda kv: kv[1]):
        action = "dropped" if s.audio_only == "drop" else "kept"
        out.append(
            ReviewSpan(
                target=f"parts.{part}",
                start=float(lo),
                end=float(hi),
                detector=DETECTOR,
                flags=("not_in_tab",),
                message=f"detector events in {label!r} that the tab does not have were {action}",
            )
        )
    return out
