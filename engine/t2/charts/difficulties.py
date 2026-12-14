"""T18: Hard, Medium and Easy from S7d's default reducer, made playable, and the published-rule lint.

The reducer (both the learned cells and the STRUM port) can write gems scan-chart rejects on a lower
difficulty: orange on Medium, orange or blue on Easy, green with orange or blue, and kick under two pads
on Easy drums. `legalise` moves or drops only those gems; the reducer itself is unchanged (S7d's gate
measured it without this step).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

from t2.charts.builder import check_published, failing_by_severity
from t2.schema.events import KICK, OPEN, Chart, Note, NoteFlag, Track
from t2.style.reducer import REDUCIBLE, TARGETS, reduce_default

#: scan-chart `difficultyForbiddenNote`: the highest fret lane, and the pair never held together.
_TOP = {"hard": 4, "medium": 3, "easy": 2}
_PAIR = {"hard": (0, 4), "medium": (0, 3)}


def legal_lanes(lanes: list[int], difficulty: str) -> dict[int, int | None]:
    """Old lane -> new lane (None: drop the gem) for one chord. A chord above the top lane moves down
    whole when it can, so its shape stays."""
    top = _TOP[difficulty]
    frets = sorted(x for x in lanes if x != OPEN)
    new: dict[int, int | None] = {x: x for x in lanes}
    if frets and frets[-1] > top:
        down = frets[-1] - top
        if frets[0] >= down:
            new.update({x: x - down for x in frets})
        else:
            for x in reversed(frets):
                if x > top:
                    free = [y for y in range(top, -1, -1) if y not in new.values()]
                    new[x] = free[0] if free else None
    if pair := _PAIR.get(difficulty):
        low, high = pair
        held = {v: k for k, v in new.items() if v is not None}
        if low in held and high in held:
            new[held[low]] = None if low + 1 in held else low + 1
    return new


def legalise(track: Track) -> tuple[Track, Counter]:
    """`track` (below Expert) without forbidden gems, and what changed."""
    log: Counter = Counter()
    by: dict[int, list] = {}
    if track.part == "drums":
        for h in track.hits:
            if NoteFlag.DOUBLE_KICK in h.flags:
                log["double_kick_dropped"] += 1
            else:
                by.setdefault(h.tick, []).append(h)
        hits = []
        for group in by.values():
            pads = {h.lane for h in group if h.lane != KICK}
            if track.difficulty == "easy" and len(pads) >= 2:
                log["kick_under_two_pads_dropped"] += sum(h.lane == KICK for h in group)
                group = [h for h in group if h.lane != KICK]
            hits += group
        return replace(track, hits=hits), log
    for n in track.notes:
        by.setdefault(n.tick, []).append(n)
    notes: list[Note] = []
    for group in by.values():
        lanes = legal_lanes([n.lane for n in group], track.difficulty)
        for n in group:
            lane = lanes[n.lane]
            if lane is None:
                log["gem_dropped"] += 1
                continue
            log["gem_moved"] += lane != n.lane
            notes.append(replace(n, lane=lane))
    return replace(track, notes=notes), +log


def add_difficulties(expert: Chart) -> Chart:
    """A copy of `expert` with the lower difficulties of every reducible part. A missing learned model
    raises (no fallback to another method)."""
    out = replace(expert, tracks=list(expert.tracks), events=list(expert.events))
    for to in TARGETS:
        out.tracks += [legalise(t)[0] for t in reduce_default(expert, to).tracks]
    return out


def lint(chart: Chart) -> dict:
    """complete.yaml on every part and difficulty: failing counts by severity and the failing rules."""
    results = check_published(chart)
    return {
        "failing_by_severity": failing_by_severity(results),
        "failing_rules": [
            {
                "rule": r.rule,
                "severity": r.severity,
                "part": r.part,
                "difficulty": r.difficulty,
                "failures": r.failures,
            }
            for r in results
            if r.failures
        ],
    }


def missing_difficulties(chart: Chart, scan_tracks: dict) -> list[str]:
    """`part/difficulty` of reducible parts that scan-chart does not see."""
    parts = sorted({t.part for t in chart.tracks if t.part in REDUCIBLE})
    return [
        f"{p}/{d}" for p in parts for d in ("expert", *TARGETS) if f"{p}/{d}" not in scan_tracks
    ]
