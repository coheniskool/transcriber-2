"""S6c: STRUM output as an Expert chart, and the minimal deterministic priors post-processor (AC-S6).

`raw_chart` is the baseline: STRUM's notes from `analysis.json` written on the song's detected tempo map, with
only what any chart writer must do (no corpus knowledge): tick snapping to the nearest 32nd or 16th-triplet
position, and the 1/3-beat sustain cutoff. Without the snap every raw note would be in the "other" grid class
and the priors would win on quantisation alone.

`apply_priors` changes a chart only where it lies outside the corpus band of its (tempo, genre) slice, and only
back to the band edge, so songs keep their own character. It never adds a note. Per Expert track, in order:

1. grid: a fine grid class (32nd or other, then triplet, then 16th) with a share over its p90 has its excess
   onsets moved to the nearest coarser position (16th, 8th, 8th), smallest move first; onsets that then
   share a tick merge.
2. density: onsets per beat over p90: the lowest-confidence onsets are dropped.
3. chords (fret parts): three-or-more share over p90: those chords keep 2 gems; chord rate over p90: chords
   keep 1 gem. Lowest-confidence chords first, highest-confidence gems kept.
   hands (drums): more simultaneous pad hits than the p90 of `max_hands` are dropped, lowest confidence first.
4. sustains (fret parts): a sustain shorter than the p10 of `sustain_len_beats_p05` is removed; a release gap
   under the p10 of `release_gap_beats_p05` shortens the sustain; a sustain share over p90 removes the
   shortest sustains.

Ties break on (confidence, tick). No randomness.
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np

from t2.schema.events import Chart, DrumHit, Note, TempoChange, TempoMap, Track
from t2.style import bins, priors
from t2.style.features import grid_codes, make_ctx

RES = 192
PARTS = ("drums", "guitar", "bass")
SNAP_STEPS = (RES // 8, RES // 6)  # 32nd and 16th triplet
CUTOFF_TICKS = RES // 3
#: (grid class of `grid_codes`, prior feature, step in ticks of the coarser grid its excess moves to)
GRID_MOVES = (
    (3, "grid_32nd", RES // 4),
    (5, "grid_other", RES // 4),
    (4, "grid_triplet", RES // 2),
    (2, "grid_16th", RES // 2),
)
P10, P90 = 2, 6  # positions in `priors.STATS`


# ── STRUM output -> chart ───────────────────────────────────────────────────────


def tempo_of(analysis: Mapping[str, Any]) -> TempoMap:
    """A tick-bearing tempo map from the detected one, else STRUM's constant tempo and phase.

    Tick 0 is put a whole number of beats before the first tempo event (at or before audio time 0).
    """
    tempo = (analysis.get("song") or {}).get("tempo") or {}
    value = tempo.get("value") if tempo.get("status") == "ok" else None
    if value and value.get("tempos"):
        events = sorted((float(t["time"]), float(t["bpm"])) for t in value["tempos"])
    else:
        s = next(
            p["by"]["settings"]
            for p in analysis["parts"].values()
            if p.get("status") == "ok" and "tempo_bpm" in p["by"]["settings"]
        )
        events = [(float(s.get("phase_offset_ms", 0.0)) / 1000.0, float(s["tempo_bpm"]))]
    t0, bpm0 = events[0]
    spb = 60.0 / bpm0
    lead = max(math.ceil(t0 / spb - 1e-9), 0)
    changes = [TempoChange(time=t0 - lead * spb, bpm=bpm0, tick=0)]
    tick, last_t, last_bpm = lead * RES, t0, bpm0
    for t, bpm in events[1:]:
        tick += max(round((t - last_t) * last_bpm / 60.0 * RES), 1)
        changes.append(TempoChange(time=t, bpm=bpm, tick=tick))
        last_t, last_bpm = t, bpm
    return TempoMap(tempos=changes, resolution=RES, origin_s=t0 - lead * spb)


def snap(tick: int) -> int:
    """Nearest 32nd or 16th-triplet position (never negative)."""
    return max(min((round(tick / s) * s for s in SNAP_STEPS), key=lambda c: (abs(c - tick), c)), 0)


def raw_chart(analysis: Mapping[str, Any]) -> Chart:
    """Expert drums, guitar and bass tracks of the finished STRUM detectors, snapped (module docstring)."""
    tm = tempo_of(analysis)
    tracks = []
    for part in PARTS:
        det = analysis["parts"].get(part) or {}
        value = det.get("value")
        if det.get("status") != "ok" or not value:
            continue
        track = Track(part=part, difficulty="expert")
        if part == "drums":
            seen = {}
            for h in value["hits"]:
                hit = DrumHit(
                    time=h["time"], lane=h["lane"], confidence=h.get("confidence"),
                    cymbal=h.get("cymbal"), flags=tuple(h.get("flags") or ()),
                    tick=snap(tm.tick_at(h["time"])),
                )  # fmt: skip
                seen.setdefault((hit.tick, hit.lane), hit)
            track.hits = [seen[k] for k in sorted(seen)]
            pro = any(h.cymbal is not None for h in track.hits)
            track.settings = {"drum_type": "four_lane_pro" if pro else "four_lane"}
        else:
            seen = {}
            for n in value["notes"]:
                if n.get("lane") is None:
                    continue
                tick = snap(tm.tick_at(n["onset"]))
                end = snap(tm.tick_at(n["offset"]))
                note = Note(
                    onset=n["onset"], offset=n["offset"], lane=n["lane"],
                    confidence=n.get("confidence"), tick=tick,
                    tick_end=end if end - tick > CUTOFF_TICKS else tick,
                )  # fmt: skip
                seen.setdefault((tick, note.lane), note)
            track.notes = [seen[k] for k in sorted(seen)]
            track.settings = {"sustain_cutoff_ticks": CUTOFF_TICKS}
        tracks.append(track)
    chart = Chart(tempo=tm, tracks=tracks)
    return retime(chart)


def retime(chart: Chart, shift_s: float = 0.0) -> Chart:
    """Event seconds from their ticks, minus `shift_s` (audio to chart clock). In place."""
    at = chart.tempo.seconds_at
    for t in chart.tracks:
        for h in t.hits:
            h.time = at(h.tick) - shift_s
        for n in t.notes:
            n.onset, n.offset = at(n.tick) - shift_s, at(n.tick_end) - shift_s
    return chart


# ── Priors post-processor ───────────────────────────────────────────────────────


def _events(track: Track) -> list:
    return track.hits if track.part == "drums" else track.notes


def _by_tick(events: list) -> dict[int, list]:
    out: dict[int, list] = {}
    for e in events:
        out.setdefault(e.tick, []).append(e)
    return out


def _conf(group: list) -> float:
    return max((e.confidence if e.confidence is not None else 1.0) for e in group)


def _move_grid(
    groups: dict[int, list], code: int, p90: float, step: int, log: Counter, name: str
) -> dict[int, list]:
    ticks = sorted(groups)
    codes = grid_codes(np.array(ticks, dtype=float), RES)
    hit = [t for t, c in zip(ticks, codes, strict=True) if c == code]
    excess = len(hit) - math.floor(p90 * len(ticks) + 1e-9)
    if excess <= 0:
        return groups
    target = {t: round(t / step) * step for t in hit}
    moving = sorted(hit, key=lambda t: (abs(target[t] - t), _conf(groups[t]), t))[:excess]
    out = {t: g for t, g in groups.items() if t not in set(moving)}
    for t in moving:
        new = target[t]
        lanes = {e.lane for e in out.get(new, [])}
        for e in groups[t]:
            if e.lane in lanes:
                log["grid_merged_gems"] += 1
                continue
            if isinstance(e, Note):
                e.tick_end = new if e.tick_end == e.tick else max(e.tick_end, new)
            e.tick = new
            out.setdefault(new, []).append(e)
        log[f"{name}_moved"] += 1
    return out


def apply_track(track: Track, total_beats: float, prior: Any, log: Counter) -> list:
    """The events of one track after rules 1 to 4; `prior(feature, i)` is a band edge or None."""
    groups = _by_tick([copy.copy(e) for e in _events(track)])
    for code, name, step in GRID_MOVES:
        if (p90 := prior(name, P90)) is not None:
            groups = _move_grid(groups, code, p90, step, log, name)

    if (p90 := prior("density_per_beat", P90)) is not None:
        excess = len(groups) - math.floor(p90 * total_beats + 1e-9)
        for t in sorted(groups, key=lambda t: (_conf(groups[t]), -t))[: max(excess, 0)]:
            del groups[t]
            log["density_dropped"] += 1

    def keep(t: int, n: int, key: str) -> None:
        ranked = sorted(groups[t], key=lambda e: (-_conf([e]), e.lane))
        log[key] += len(ranked) - n
        groups[t] = ranked[:n]

    if track.part == "drums":
        if (hands := prior("max_hands", P90)) is not None:
            for t, g in groups.items():
                pads = sorted((e for e in g if e.lane != 0), key=lambda e: (-_conf([e]), e.lane))
                if len(pads) > int(hands):
                    drop = {id(e) for e in pads[int(hands) :]}
                    log["hands_dropped"] += len(drop)
                    groups[t] = [e for e in g if id(e) not in drop]
    else:
        for feature, size, to in (("chord_size3_share", 3, 2), ("chord_rate", 2, 1)):
            if (p90 := prior(feature, P90)) is None:
                continue
            big = [t for t, g in groups.items() if len(g) >= size]
            excess = len(big) - math.floor(p90 * len(groups) + 1e-9)
            for t in sorted(big, key=lambda t: (_conf(groups[t]), t))[: max(excess, 0)]:
                keep(t, to, f"{feature}_gems_dropped")
        _sustains(groups, prior, log)
    return sorted((e for g in groups.values() for e in g), key=lambda e: (e.tick, e.lane))


def _sustains(groups: dict[int, list], prior: Any, log: Counter) -> None:
    ticks = sorted(groups)
    shortest = prior("sustain_len_beats_p05", P10)
    gap = prior("release_gap_beats_p05", P10)

    def clear(t: int) -> None:
        for e in groups[t]:
            e.tick_end = e.tick

    def length(t: int) -> int:
        return max(e.tick_end - e.tick for e in groups[t])

    for i, t in enumerate(ticks):
        if not length(t):
            continue
        if gap is not None and i + 1 < len(ticks):
            limit = ticks[i + 1] - round(gap * RES)
            for e in groups[t]:
                if e.tick_end > limit:
                    e.tick_end = max(limit, e.tick)
                    log["sustain_gap_trimmed"] += 1
        floor = max(CUTOFF_TICKS + 1, round(shortest * RES) if shortest is not None else 0)
        if 0 < length(t) < floor:
            clear(t)
            log["sustain_short_removed"] += 1
    if (p90 := prior("sustain_share", P90)) is not None:
        held = [t for t in ticks if length(t)]
        excess = len(held) - math.floor(p90 * len(ticks) + 1e-9)
        for t in sorted(held, key=lambda t: (length(t), t))[: max(excess, 0)]:
            clear(t)
            log["sustain_share_removed"] += 1


def apply_priors(
    chart: Chart,
    priors_data: Mapping[str, Any],
    *,
    genre: str | None,
    cfg: Mapping[str, Any] | None = None,
) -> tuple[Chart, dict[str, dict[str, int]]]:
    """(new chart, {part: change counts}). The input chart is not changed."""
    cfg = cfg or bins.load_bins()
    ctx = make_ctx(chart)
    dims = {
        "tempo": bins.tempo_bin(ctx.bpm_median, cfg),
        "genre": bins.genre_family(genre, cfg),
    }
    tracks, changes = [], {}
    for t in chart.tracks:
        entry = priors_data["parts"].get(t.part, {}).get("expert")

        def prior(feature: str, i: int, entry=entry) -> float | None:
            if entry is None:
                return None
            stats = priors.lookup(entry, feature, **dims)["stats"]
            return None if stats is None else float(stats[i])

        log: Counter = Counter()
        events = apply_track(t, ctx.total_beats, prior, log)
        new = Track(part=t.part, difficulty=t.difficulty, settings=dict(t.settings))
        setattr(new, "hits" if t.part == "drums" else "notes", events)
        tracks.append(new)
        changes[t.part] = dict(sorted(log.items()))
    return retime(Chart(tempo=chart.tempo, tracks=tracks)), changes
