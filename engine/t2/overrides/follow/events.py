"""Tab events and audio events (R18b design sections 1.2 and 1.6).

A tab event is a chord, or kick + cymbal: notes whose onsets fall within `cluster_s` of the first note
of the group. Tab times are score-time seconds, a relative clock only; they are never emitted.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from t2.overrides.tab import TabRef
    from t2.schema.events import Track

_SECTION_RE = re.compile(r"^\[?\s*section\b[\s:_-]*(.*?)\]?$", re.IGNORECASE)
_BLOCK_BEATS = 16
_DEFAULT_BPM = 120.0


@dataclass(frozen=True, slots=True)
class TabEvent:
    index: int
    score_s: float
    end_s: float
    lanes: tuple[int, ...] = ()
    cymbal: tuple[bool | None, ...] = ()  # parallel to `lanes`
    pitches: tuple[int, ...] = ()
    velocity: int | None = None
    section: int = 0


@dataclass(frozen=True, slots=True)
class AudioEvent:
    index: int
    time_s: float
    source: Literal["detector", "onset"]
    detector_index: int | None = None  # index among the clustered detector events
    lanes: tuple[int, ...] = ()
    pitches: tuple[int, ...] = ()


def _cluster(times: list[float], cluster_s: float) -> list[list[int]]:
    """Indices (into `times`, which must be sorted) grouped by distance to the group's first time."""
    groups: list[list[int]] = []
    start = 0.0
    for i, t in enumerate(times):
        if groups and t - start <= cluster_s:
            groups[-1].append(i)
        else:
            groups.append([i])
            start = t
    return groups


def _merge_cymbal(flags: list[bool | None]) -> bool | None:
    known = [f for f in flags if f is not None]
    if not known:
        return None
    return any(known)


def tab_events(track: Track, cluster_s: float = 0.030) -> list[TabEvent]:
    """Group a tab track into events. Drum tracks use `hits`; pitched tracks use `notes`."""
    out: list[TabEvent] = []
    if track.hits:
        hits = sorted(track.hits, key=lambda h: h.time)
        for g in _cluster([h.time for h in hits], cluster_s):
            members = [hits[i] for i in g]
            lanes = tuple(sorted({h.lane for h in members}))
            cym = tuple(_merge_cymbal([h.cymbal for h in members if h.lane == ln]) for ln in lanes)
            vels = [h.velocity for h in members if h.velocity is not None]
            t = members[0].time
            out.append(
                TabEvent(
                    index=len(out),
                    score_s=t,
                    end_s=t,
                    lanes=lanes,
                    cymbal=cym,
                    velocity=max(vels) if vels else None,
                )
            )
        return out
    notes = sorted((n for n in track.notes if n.pitch is not None), key=lambda n: n.onset)
    for g in _cluster([n.onset for n in notes], cluster_s):
        members = [notes[i] for i in g]
        t = members[0].onset
        vels = [n.velocity for n in members if n.velocity is not None]
        out.append(
            TabEvent(
                index=len(out),
                score_s=t,
                end_s=max(max(n.offset for n in members), t),
                pitches=tuple(sorted({int(n.pitch) for n in members})),  # type: ignore[arg-type]
                velocity=max(vels) if vels else None,
            )
        )
    return out


def tab_sections(ref: TabRef, events: list[TabEvent]) -> list[tuple[float, float, str]]:
    """Score-time spans (start, end, label) covering the events.

    Uses the tab's own section markers (`section ...` text events of the track) when there are any;
    otherwise 16-beat blocks at the tab tempo. (The design prefers 4-bar blocks from the time
    signatures; `TabRef` carries no meter, so blocks stay the spike's 16 beats.)
    """
    if not events:
        return []
    end = max(e.end_s for e in events) + 1e-6
    marks: list[tuple[float, str]] = []
    for te in ref.track.text_events:
        m = _SECTION_RE.match(te.text.strip())
        if m:
            marks.append((float(te.time), m.group(1).strip() or te.text.strip()))
    marks.sort()
    if marks:
        first = min(0.0, events[0].score_s)
        starts: list[float] = []
        labels: list[str] = []
        if marks[0][0] > first:
            starts.append(first)
            labels.append("(start)")
        for t, lab in marks:
            if starts and t <= starts[-1]:
                labels[-1] = lab
                continue
            starts.append(t)
            labels.append(lab)
        return [
            (s, starts[i + 1] if i + 1 < len(starts) else end, labels[i])
            for i, s in enumerate(starts)
        ]
    bpm = ref.tempo_bpm if ref.tempo_bpm and ref.tempo_bpm > 0 else _DEFAULT_BPM
    block = _BLOCK_BEATS * 60.0 / bpm
    n = max(1, int(np.ceil(end / block)))
    return [(i * block, min((i + 1) * block, end), f"block {i + 1}") for i in range(n)]


def assign_sections(
    events: list[TabEvent], sections: list[tuple[float, float, str]]
) -> list[TabEvent]:
    """Copies of `events` with `section` set to the index of the span holding their score time."""
    if not sections:
        return list(events)
    starts = np.array([s for s, _, _ in sections])
    out = []
    for e in events:
        k = int(np.searchsorted(starts, e.score_s, side="right")) - 1
        out.append(dataclasses.replace(e, section=min(max(k, 0), len(sections) - 1)))
    return out


def audio_events(
    detected: Track | None, onsets_s: np.ndarray, cluster_s: float = 0.030
) -> list[AudioEvent]:
    """Detector events first (clustered like the tab), then stem-envelope onsets that no detector
    event is within `cluster_s` of. Sorted by time; the result is indexed in that order."""
    raw: list[AudioEvent] = []
    if detected is not None:
        if detected.hits:
            hits = sorted(detected.hits, key=lambda h: h.time)
            for g in _cluster([h.time for h in hits], cluster_s):
                m = [hits[i] for i in g]
                raw.append(
                    AudioEvent(
                        0,
                        float(m[0].time),
                        "detector",
                        detector_index=len(raw),
                        lanes=tuple(sorted({h.lane for h in m})),
                    )
                )
        else:
            notes = sorted(
                (n for n in detected.notes if n.pitch is not None), key=lambda n: n.onset
            )
            for g in _cluster([n.onset for n in notes], cluster_s):
                m = [notes[i] for i in g]
                raw.append(
                    AudioEvent(
                        0,
                        float(m[0].onset),
                        "detector",
                        detector_index=len(raw),
                        pitches=tuple(sorted({int(n.pitch) for n in m})),  # type: ignore[arg-type]
                    )
                )
    extra = np.asarray(onsets_s, dtype=float)
    if raw and len(extra):
        d = np.array([e.time_s for e in raw])  # sorted
        pos = np.searchsorted(d, extra)
        lo = np.abs(extra - d[np.clip(pos - 1, 0, len(d) - 1)])
        hi = np.abs(extra - d[np.clip(pos, 0, len(d) - 1)])
        extra = extra[np.minimum(lo, hi) > cluster_s]
    raw.extend(AudioEvent(0, float(t), "onset") for t in np.sort(extra))
    raw.sort(key=lambda e: e.time_s)
    return [dataclasses.replace(e, index=i) for i, e in enumerate(raw)]
