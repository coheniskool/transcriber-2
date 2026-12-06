"""S3: chart feature extraction (SPEC-chart-style section 3).

Reads each gold-set song with S2's readers (`read_midi_chart`, `read_chart_file`) and writes one row per
song x part x difficulty to `features.parquet` (plus a `_song` row per song, and a long section table
`features-sections.parquet`). Section 3.6 (chart against audio) lives in `audio_align.py` and is merged on.

Row key: `alias, part, difficulty` (`alias` is the S2d hash alias; `id` is the library id, kept outside git).
`difficulty` is `none` for vocals and the `_song` row. Features are plain numbers (NaN when the denominator
is zero) so S4 can mine them with pandas; the few structured ones (`chord_shapes_json`, `section_names`)
are a JSON string and a list.

Counting rules (they decide every share below):
- An **onset** is one tick of a track. Same-tick, same-lane duplicates collapse (docs/chart-encoding.md:
  the reader keeps them, the canonicaliser collapses them; `N 0` + `N 32` on one tick is one kick with
  the double-kick flag, as in scan-chart).
- Time is chart time; beats are quarter notes (`resolution` ticks). Density is onsets over the song
  duration (the `[end]` event, else the last event of any track), so it is comparable across difficulties.
- Sustain length applies the cutoff (`sustain_ticks`), so a written length under the cutoff is no sustain.
- Parts the readers do not decode (GHL 6-fret, pro keys, pro guitar/bass, `PART DRUMS_2X`) produce no rows;
  the `_song` row lists them in `skipped_tracks`.

Run: `uv run t2 style measure` (see `register`). CPU only.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from t2.charts.crosscheck import song_alias
from t2.charts.midi_notes import played_drum, sustain_ticks
from t2.schema import Chart, NoteFlag, SpanKind, Track
from t2.schema.events import OPEN

NAN = float("nan")
FRET_PARTS = ("guitar", "bass", "rhythm", "guitar_coop", "keys")
VOCAL_PARTS = ("vocals", "harm1", "harm2", "harm3")
_DIFF_ORDER = ("expert", "hard", "medium", "easy")
_LANE_LETTER = {0: "G", 1: "R", 2: "Y", 3: "B", 4: "O", OPEN: "open"}
_GRID = ("4th", "8th", "16th", "32nd", "triplet", "other")
_FORCED = {NoteFlag.FORCE_HOPO, NoteFlag.FORCE_STRUM, NoteFlag.FORCE_FLIP}
_SKIP_MARKERS = (
    (b"GHL", "ghl"),
    (b"REAL_KEYS", "pro_keys"),
    (b"REAL_GUITAR", "pro_guitar"),
    (b"REAL_BASS", "pro_bass"),
    (b"DRUMS_2X", "drums_2x"),
)


def alias_of(song_id: str) -> str:
    return song_alias(song_id)


# ── Context ─────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Onset:
    """All gems of one track at one tick."""

    tick: int
    time: float
    lanes: tuple[int, ...]
    sus: int = 0  # ticks, after the sustain cutoff
    kind: str = "strum"  # fret parts: strum / hopo / tap
    forced: bool = False
    cymbals: tuple[int, ...] = ()  # drums: lanes played as cymbals
    double_kick: bool = False


class Anchors:
    """Vectorised tick <-> seconds for one tempo map (TempoMap.seconds_at rebuilds its anchors per call)."""

    def __init__(self, chart: Chart):
        tm = chart.tempo
        self.res = int(tm.resolution or 192)
        ticks, secs, spt = tm._anchors()
        self.ticks = np.asarray(ticks, dtype=float)
        self.secs = np.asarray(secs, dtype=float)
        self.spt = np.asarray(spt, dtype=float)

    def sec(self, tick: Any) -> Any:
        t = np.asarray(tick, dtype=float)
        i = np.clip(np.searchsorted(self.ticks, t, side="right") - 1, 0, len(self.ticks) - 1)
        return self.secs[i] + (t - self.ticks[i]) * self.spt[i]

    def tick(self, seconds: Any) -> Any:
        s = np.asarray(seconds, dtype=float)
        i = np.clip(np.searchsorted(self.secs, s, side="right") - 1, 0, len(self.secs) - 1)
        return self.ticks[i] + (s - self.secs[i]) / self.spt[i]


@dataclass(slots=True)
class Ctx:
    res: int
    duration_s: float
    total_beats: float
    bpm_median: float
    anchors: Anchors
    sections: list[tuple[int, float, float, str]]  # (tick, start_s, end_s, name)
    ts: list[tuple[int, int]]  # (tick, measure length in ticks)
    section_ticks: list[int]


def _track_extent(t: Track) -> float:
    ends = [n.offset for n in t.notes] + [h.time for h in t.hits] + [s.end for s in t.spans]
    return max(ends, default=0.0)


def make_ctx(chart: Chart) -> Ctx:
    anchors = Anchors(chart)
    res = anchors.res
    end_ev = [
        e.time
        for e in chart.events
        if e.text.strip().strip("[]").strip().strip('"').lower() == "end"
    ]
    last = max(
        [_track_extent(t) for t in chart.tracks] + [s.start for s in chart.sections], default=0.0
    )
    dur = max(min(end_ev) if end_ev else 0.0, last)
    dur = max(dur, 1e-6)
    secs = [(s.tick or 0, s.start, s.name) for s in chart.sections]
    sections = []
    for i, (tick, start, name) in enumerate(secs):
        end = secs[i + 1][1] if i + 1 < len(secs) else dur
        sections.append((tick, start, max(end, start), name))
    ts = sorted(
        (t.tick or 0, max(1, res * 4 * t.numerator // max(t.denominator, 1)))
        for t in chart.tempo.time_signatures
    )
    if not ts or ts[0][0] != 0:
        ts.insert(0, (0, res * 4))
    bpms = [c.bpm for c in chart.tempo.tempos] or [120.0]
    return Ctx(
        res=res,
        duration_s=dur,
        total_beats=float(anchors.tick(dur)) / res,
        bpm_median=float(np.median(bpms)),
        anchors=anchors,
        sections=sections,
        ts=ts,
        section_ticks=[s[0] for s in sections],
    )


# ── Onsets ──────────────────────────────────────────────────────────────────────


def track_onsets(track: Track) -> list[Onset]:
    """Group a track's gems into onsets (one per tick)."""
    if track.part == "drums":
        return _drum_onsets(track)
    by: dict[int, list] = {}
    for n in track.notes:
        if n.tick is None:
            continue
        by.setdefault(n.tick, []).append(n)
    out = []
    is_fret = track.part in FRET_PARTS
    for tick, notes in sorted(by.items()):
        lanes = tuple(sorted({n.lane for n in notes if n.lane is not None})) if is_fret else ()
        kinds = {n.kind for n in notes}
        kind = "tap" if "tap" in kinds else "hopo" if "hopo" in kinds else "strum"
        sus = max((sustain_ticks(n, track) for n in notes if n.tick_end is not None), default=0)
        forced = any(f in _FORCED for n in notes for f in n.flags)
        out.append(Onset(tick, notes[0].onset, lanes, sus, kind, forced))
    return out


def _drum_onsets(track: Track) -> list[Onset]:
    dtype = str(track.settings.get("drum_type", "four_lane"))
    by: dict[int, list] = {}
    for h in track.hits:
        if h.tick is not None:
            by.setdefault(h.tick, []).append(h)
    out = []
    for tick, hits in sorted(by.items()):
        played = [played_drum(h, dtype) for h in hits]
        lanes = tuple(sorted({ln for ln, _ in played}))
        cyms = tuple(sorted({ln for ln, c in played if c}))
        dk = any(NoteFlag.DOUBLE_KICK in h.flags for h in hits)
        out.append(Onset(tick, hits[0].time, lanes, cymbals=cyms, double_kick=dk))
    return out


# ── Small numeric helpers ───────────────────────────────────────────────────────


def _share(num: float, den: float) -> float:
    return num / den if den else NAN


def _pct(values: Iterable[float], q: float) -> float:
    v = np.asarray(list(values), dtype=float)
    return float(np.percentile(v, q)) if v.size else NAN


def _mean(values: Iterable[float]) -> float:
    v = np.asarray(list(values), dtype=float)
    return float(v.mean()) if v.size else NAN


def grid_codes(ticks: np.ndarray, res: int, tol: float = 0.006) -> np.ndarray:
    """0 4th, 1 8th, 2 16th, 3 32nd, 4 triplet (1/3 or 1/6 of a beat), 5 other; `tol` in beats."""
    pos = (np.asarray(ticks, dtype=float) % res) / res
    code = np.full(pos.shape, 5, dtype=int)

    def near(mult: float, odd: bool = False) -> np.ndarray:
        x = pos * mult
        r = np.abs(x - np.round(x)) / mult
        ok = r < tol
        return ok & (np.round(x) % 2 == 1) if odd else ok

    # most specific last so it wins only where nothing coarser matched
    code[near(6, odd=True) | near(3)] = 4
    code[near(8, odd=True)] = 3
    code[near(4, odd=True)] = 2
    code[near(2, odd=True)] = 1
    code[near(1)] = 0
    return code


def _strength(ticks: np.ndarray, ctx: Ctx) -> np.ndarray:
    """2 downbeat, 1 beat (not downbeat), 0 off the beat."""
    ticks = np.asarray(ticks, dtype=int)
    on_beat = ticks % ctx.res == 0
    starts = np.array([t for t, _ in ctx.ts])
    lens = np.array([m for _, m in ctx.ts])
    i = np.clip(np.searchsorted(starts, ticks, side="right") - 1, 0, len(starts) - 1)
    down = on_beat & ((ticks - starts[i]) % lens[i] == 0)
    return np.where(down, 2, np.where(on_beat, 1, 0))


# ── Common features ─────────────────────────────────────────────────────────────


def _section_bounds(ctx: Ctx) -> list[tuple[float, float, str]]:
    return [(s, e, n) for _, s, e, n in ctx.sections if e > s]


def common_features(on: list[Onset], ctx: Ctx, part_gems: int) -> dict[str, float]:
    n = len(on)
    f: dict[str, float] = {
        "n_gems": float(part_gems),
        "n_onsets": float(n),
        "density_per_s": n / ctx.duration_s,
        "density_per_beat": _share(n, ctx.total_beats),
        "bpm_median": ctx.bpm_median,
        "duration_s": ctx.duration_s,
    }
    times = np.array([o.time for o in on])
    ticks = np.array([o.tick for o in on])
    f["first_onset_s"] = float(times[0]) if n else NAN
    f["last_onset_s"] = float(times[-1]) if n else NAN
    codes = grid_codes(ticks, ctx.res) if n else np.array([], dtype=int)
    for i, name in enumerate(_GRID):
        f[f"grid_{name}"] = _share(float((codes == i).sum()), n)
    # density per section (or 20 s windows when the chart has fewer than 2 sections)
    bounds = _section_bounds(ctx)
    if len(bounds) < 2:
        edges = np.arange(0.0, ctx.duration_s + 20.0, 20.0)
        bounds = [(a, min(b, ctx.duration_s), "") for a, b in itertools.pairwise(edges)]
    dens = []
    for a, b, _ in bounds:
        if b - a >= 1.0:
            dens.append(float(((times >= a) & (times < b)).sum()) / (b - a))
    mean_d = f["density_per_s"]
    f["density_peak_to_mean"] = max(dens) / mean_d if dens and mean_d > 0 else NAN
    return f


def section_type(name: str) -> str:
    words = re.sub(r"[^a-z ]", " ", name.lower()).split()
    words = [w for w in words if len(w) > 1]
    return words[0] if words else "other"


def section_rows(track: Track, ctx: Ctx) -> list[dict[str, Any]]:
    """Per-section onset counts and density of one track."""
    on = track_onsets(track)
    times = np.array([o.time for o in on])
    rows = []
    for i, (a, b, name) in enumerate(_section_bounds(ctx)):
        k = int(((times >= a) & (times < b)).sum()) if len(times) else 0
        rows.append(
            {
                "part": track.part,
                "difficulty": track.difficulty or "none",
                "section_idx": i,
                "section_name": name,
                "section_type": section_type(name),
                "start_s": a,
                "end_s": b,
                "onsets": k,
                "density_per_s": k / (b - a),
            }
        )
    return rows


def _span_features(
    track: Track, on: list[Onset], ctx: Ctx, prefix: str, kind: SpanKind
) -> dict[str, float]:
    spans = [
        s for s in track.spans if s.kind == kind and s.tick is not None and s.tick_end is not None
    ]
    f = {f"{prefix}_count": float(len(spans))}
    if not spans:
        return f
    res = ctx.res
    lens = [(s.tick_end - s.tick) / res for s in spans]
    f[f"{prefix}_len_beats_mean"] = float(np.mean(lens))
    f[f"{prefix}_time_share"] = sum(s.end - s.start for s in spans) / ctx.duration_s
    spans.sort(key=lambda s: s.tick)
    gaps = [(b.tick - a.tick_end) / res for a, b in itertools.pairwise(spans)]
    f[f"{prefix}_gap_beats_mean"] = _mean(gaps)
    near = res  # within one beat of a section start
    f[f"{prefix}_at_section_start_share"] = _share(
        sum(any(abs(s.tick - t) <= near for t in ctx.section_ticks) for s in spans), len(spans)
    )
    ticks = np.array([o.tick for o in on])
    inside = []
    last_sus = 0
    for s in spans:
        idx = np.nonzero((ticks >= s.tick) & (ticks < s.tick_end))[0] if len(ticks) else []
        inside.append(any(on[i].sus > 0 for i in idx))
        last_sus += bool(len(idx) and on[idx[-1]].sus > 0)
    f[f"{prefix}_with_sustain_share"] = _share(sum(inside), len(spans))
    f[f"{prefix}_ends_on_sustain_share"] = _share(last_sus, len(spans))
    return f


# ── Fret features (guitar, bass, rhythm, co-op, 5-lane keys) ────────────────────


def _shape(lanes: tuple[int, ...]) -> str:
    return "".join(_LANE_LETTER.get(ln, "?") if ln != OPEN else "(open)" for ln in lanes)


def fret_features(track: Track, on: list[Onset], ctx: Ctx) -> dict[str, float | str]:
    n = len(on)
    res = ctx.res
    f: dict[str, float | str] = {}
    sizes = np.array([len(o.lanes) for o in on])
    f["chord_rate"] = _share(float((sizes >= 2).sum()), n)
    for k in (2, 3, 4, 5):
        f[f"chord_size{k}_share"] = _share(float((sizes == k).sum()), n)
    chords = [o.lanes for o in on if len(o.lanes) >= 2]
    shapes = Counter(_shape(c) for c in chords)
    f["chord_shapes_json"] = json.dumps(dict(shapes.most_common(15)))
    f["chord_span_mean"] = _mean(max(c) - min(c) for c in chords if OPEN not in c)
    f["go_chord_share"] = _share(sum(0 in c and 4 in c for c in chords), n)
    for ln in range(5):
        f[f"lane_share_{ln}"] = _share(sum(ln in o.lanes for o in on), n)
    f["open_share"] = _share(sum(OPEN in o.lanes for o in on), n)
    # movement between consecutive single (non-open) notes
    singles = [
        (i, o.lanes[0]) for i, o in enumerate(on) if len(o.lanes) == 1 and o.lanes[0] != OPEN
    ]
    jumps = [abs(b - a) for (i, a), (j, b) in itertools.pairwise(singles) if j == i + 1]
    f["jump_mean"] = _mean(jumps)
    f["jump_ge3_share"] = _share(sum(j >= 3 for j in jumps), len(jumps))
    f["repeat_rate"] = _share(sum(j == 0 for j in jumps), len(jumps))
    f["lanes_used"] = float(len({ln for o in on for ln in o.lanes if ln != OPEN}))
    # sustains
    sus = [(i, o) for i, o in enumerate(on) if o.sus > 0]
    f["sustain_share"] = _share(len(sus), n)
    lens = [o.sus / res for _, o in sus]
    f["sustain_len_beats_min"] = min(lens) if lens else NAN
    f["sustain_len_beats_p05"] = _pct(lens, 5)
    f["sustain_len_beats_median"] = _pct(lens, 50)
    secs = [float(ctx.anchors.sec(o.tick + o.sus) - ctx.anchors.sec(o.tick)) for _, o in sus]
    f["sustain_len_s_min"] = min(secs) if secs else NAN
    gaps = [(on[i + 1].tick - (o.tick + o.sus)) / res for i, o in sus if i + 1 < n]
    f["release_gap_beats_min"] = min(gaps) if gaps else NAN
    f["release_gap_beats_p05"] = _pct(gaps, 5)
    f["release_gap_beats_median"] = _pct(gaps, 50)
    f["sustain_touching_next_share"] = _share(sum(g <= 0 for g in gaps), len(gaps))
    # HOPO / tap / forcing
    for k in ("strum", "hopo", "tap"):
        f[f"{k}_share"] = _share(sum(o.kind == k for o in on), n)
    f["forced_share"] = _share(sum(o.forced for o in on), n)
    f["hopo_threshold_ticks"] = float(track.settings.get("hopo_threshold_ticks", NAN))
    f["hopo_threshold_beats"] = f["hopo_threshold_ticks"] / res
    # span markers
    for kind, name in (
        (SpanKind.TREMOLO, "tremolo"),
        (SpanKind.TRILL, "trill"),
        (SpanKind.SOLO, "solo"),
    ):
        f.update(_span_features(track, on, ctx, name, kind))
    return f


# ── Drum features ───────────────────────────────────────────────────────────────


def drum_features(track: Track, on: list[Onset], ctx: Ctx) -> dict[str, float | str]:
    n = len(on)
    res = ctx.res
    f: dict[str, float | str] = {"drum_type": str(track.settings.get("drum_type", ""))}
    hands = np.array([len([ln for ln in o.lanes if ln != 0]) for o in on])
    total = np.array([len(o.lanes) for o in on])
    f["max_hands"] = float(hands.max()) if n else NAN
    f["max_simultaneous"] = float(total.max()) if n else NAN
    f["hands2_share"] = _share(float((hands == 2).sum()), n)
    f["hands3_share"] = _share(float((hands >= 3).sum()), n)
    hits = sum(total)
    for ln, name in (
        (0, "kick"),
        (1, "snare"),
        (2, "yellow"),
        (3, "blue"),
        (4, "green"),
        (5, "orange"),
    ):
        f[f"lane_hits_share_{name}"] = _share(sum(ln in o.lanes for o in on), hits)
    ybg = sum(len([ln for ln in o.lanes if ln in (2, 3, 4)]) for o in on)
    f["cymbal_share_of_toms_cymbals"] = _share(
        sum(len([ln for ln in o.cymbals if ln in (2, 3, 4)]) for o in on), ybg
    )
    f["has_cymbal_info"] = float(any(h.cymbal is not None for h in track.hits))
    f["kick_snare_same_tick_share"] = _share(sum(0 in o.lanes and 1 in o.lanes for o in on), n)
    kicks = [o for o in on if 0 in o.lanes]
    kt = np.array([o.tick for o in kicks])
    f["kick_onsets"] = float(len(kicks))
    f["kick_share"] = _share(len(kicks), n)
    f["kick_per_beat"] = _share(len(kicks), ctx.total_beats)
    f["double_kick_onsets"] = float(sum(o.double_kick for o in kicks))
    f["double_kick_share"] = _share(sum(o.double_kick for o in kicks), len(kicks))
    if len(kicks):
        codes = grid_codes(kt, res)
        f["kick_on_beat_share"] = _share(float((codes == 0).sum()), len(kicks))
        f["kick_16th_share"] = _share(float((codes == 2).sum()), len(kicks))
        f["kick_finer_than_8th_share"] = _share(float(np.isin(codes, (2, 3, 4)).sum()), len(kicks))
        gaps = np.diff(kt) / res
    else:
        f["kick_on_beat_share"] = f["kick_16th_share"] = f["kick_finer_than_8th_share"] = NAN
        gaps = np.array([])
    f["kick_gap_beats_min"] = float(gaps.min()) if gaps.size else NAN
    f["kick_gap_beats_median"] = _pct(gaps, 50)
    f["kick_fast_pair_share"] = _share(float((gaps <= 0.5).sum()), gaps.size)
    f.update(_span_features(track, on, ctx, "fill", SpanKind.FILL))
    f.update(_span_features(track, on, ctx, "roll", SpanKind.ROLL))
    f.update(_span_features(track, on, ctx, "swell", SpanKind.SWELL))
    disco = [h for h in track.hits if NoteFlag.DISCO in h.flags or NoteFlag.DISCO_NOFLIP in h.flags]
    f["disco_hit_share"] = _share(len(disco), len(track.hits))
    f["disco_flip_hits"] = float(sum(NoteFlag.DISCO in h.flags for h in track.hits))
    f.update(_span_features(track, on, ctx, "sp", SpanKind.STAR_POWER))
    return f


# ── Vocal features ──────────────────────────────────────────────────────────────


def vocal_features(track: Track, ctx: Ctx) -> dict[str, float]:
    notes = [n for n in track.notes if n.tick is not None]
    pitched = [n for n in notes if n.pitch is not None and NoteFlag.PITCHLESS not in n.flags]
    f: dict[str, float] = {
        "talkie_share": _share(sum(NoteFlag.PITCHLESS in n.flags for n in notes), len(notes)),
        "slide_share": _share(sum(NoteFlag.SLIDE in n.flags for n in notes), len(notes)),
        "n_lyrics": float(len(track.lyrics)),
    }
    pitches = [n.pitch for n in pitched]
    f["pitch_min"] = float(min(pitches)) if pitches else NAN
    f["pitch_max"] = float(max(pitches)) if pitches else NAN
    f["pitch_range"] = float(max(pitches) - min(pitches)) if pitches else NAN
    f["pitch_median"] = _pct(pitches, 50)
    ph = sorted((s for s in track.spans if s.kind == SpanKind.PHRASE), key=lambda s: s.start)
    f["phrase_count"] = float(len(ph))
    lens = [s.end - s.start for s in ph]
    gaps = [b.start - a.end for a, b in itertools.pairwise(ph)]
    f["phrase_len_s_mean"] = _mean(lens)
    f["phrase_len_s_median"] = _pct(lens, 50)
    f["phrase_len_s_max"] = max(lens) if lens else NAN
    f["phrase_gap_s_mean"] = _mean(gaps)
    f["phrase_gap_s_median"] = _pct(gaps, 50)
    f["singing_time_share"] = sum(lens) / ctx.duration_s if lens else NAN
    f["notes_per_phrase"] = _share(len(notes), len(ph))
    return f


# ── One track ───────────────────────────────────────────────────────────────────


def track_features(track: Track, ctx: Ctx) -> dict[str, Any]:
    on = track_onsets(track)
    gems = len(track.hits) if track.part == "drums" else len(track.notes)
    f: dict[str, Any] = common_features(on, ctx, gems)
    if track.part == "drums":
        f.update(drum_features(track, on, ctx))
    elif track.part in FRET_PARTS:
        f.update(fret_features(track, on, ctx))
        f.update(_span_features(track, on, ctx, "sp", SpanKind.STAR_POWER))
    elif track.part in VOCAL_PARTS:
        f.update(vocal_features(track, ctx))
        f.update(_span_features(track, on, ctx, "sp", SpanKind.STAR_POWER))
    return f


# ── Difficulty reduction (3.1) ──────────────────────────────────────────────────


def reduction_features(up: list[Onset], low: list[Onset], ctx: Ctx) -> dict[str, float | str]:
    """How the lower difficulty was made from the next harder one, matched on tick."""
    lowmap = {o.tick: o for o in low}
    upticks = {o.tick for o in up}
    f: dict[str, float | str] = {
        "red_kept_share": _share(len(low), len(up)),
        "red_lower_in_upper_share": _share(sum(o.tick in upticks for o in low), len(low)),
    }
    if not up:
        return f
    ticks = np.array([o.tick for o in up])
    strength = _strength(ticks, ctx)
    kept = np.array([o.tick in lowmap for o in up])
    for code, name in ((2, "downbeat"), (1, "beat"), (0, "off")):
        m = strength == code
        f[f"red_survive_{name}"] = _share(float(kept[m].sum()), float(m.sum()))
    sus = np.array([o.sus > 0 for o in up])
    f["red_survive_sustained"] = _share(float(kept[sus].sum()), float(sus.sum()))
    f["red_survive_unsustained"] = _share(float(kept[~sus].sum()), float((~sus).sum()))
    ext = np.array([bool({0, 4, OPEN} & set(o.lanes)) for o in up])
    f["red_survive_extreme_lane"] = _share(float(kept[ext].sum()), float(ext.sum()))
    f["red_survive_inner_lane"] = _share(float(kept[~ext].sum()), float((~ext).sum()))
    kick = np.array([0 in o.lanes for o in up])
    f["red_survive_kick"] = _share(float(kept[kick].sum()), float(kick.sum()))
    chords = [o for o in up if len(o.lanes) >= 2 and o.tick in lowmap]
    allc = [o for o in up if len(o.lanes) >= 2]
    f["red_chord_kept_share"] = _share(len(chords), len(allc))
    f["red_chord_stays_chord_share"] = _share(
        sum(len(lowmap[o.tick].lanes) >= 2 for o in chords), len(allc)
    )
    f["red_chord_to_single_share"] = _share(
        sum(len(lowmap[o.tick].lanes) < 2 for o in chords), len(chords)
    )
    f["red_matched_size_ratio"] = _mean(
        len(lowmap[o.tick].lanes) / len(o.lanes) for o in up if o.tick in lowmap and o.lanes
    )
    cu = grid_codes(ticks, ctx.res)
    cl = grid_codes(np.array([o.tick for o in low]), ctx.res) if low else np.array([], dtype=int)
    fine = (2, 3, 4)
    f["red_grid_fine_delta"] = _share(float(np.isin(cl, fine).sum()), len(cl)) - _share(
        float(np.isin(cu, fine).sum()), len(cu)
    )
    return f


# ── Rows ────────────────────────────────────────────────────────────────────────


def chart_rows(chart: Chart, alias: str, meta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row per track (with `red_*` columns on every difficulty that has a harder one)."""
    ctx = make_ctx(chart)
    base = {"alias": alias, **meta}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    onsets: dict[tuple[str, str], list[Onset]] = {}
    for t in chart.tracks:
        diff = t.difficulty or "none"
        key = (t.part, diff)
        if key in rows:
            continue
        onsets[key] = track_onsets(t)
        rows[key] = {**base, "part": t.part, "difficulty": diff, **track_features(t, ctx)}
    for part in {p for p, _ in rows}:
        have = [d for d in _DIFF_ORDER if (part, d) in rows]
        for up, low in itertools.pairwise(have):
            rows[part, low]["red_from"] = up
            rows[part, low].update(reduction_features(onsets[part, up], onsets[part, low], ctx))
    return list(rows.values())


def song_features(chart: Chart, ctx: Ctx) -> dict[str, Any]:
    tm = chart.tempo
    bpms = [c.bpm for c in tm.tempos] or [120.0]
    mins = ctx.duration_s / 60.0
    return {
        "format": chart.format or "",
        "resolution": float(ctx.res),
        "duration_s": ctx.duration_s,
        "bpm_min": float(min(bpms)),
        "bpm_median": ctx.bpm_median,
        "bpm_max": float(max(bpms)),
        "tempo_changes": float(len(tm.tempos)),
        "tempo_changes_per_min": len(tm.tempos) / mins,
        "ts_events": float(len(tm.time_signatures)),
        "ts_set": ",".join(sorted({f"{t.numerator}/{t.denominator}" for t in tm.time_signatures})),
        "n_sections": float(len(chart.sections)),
        "section_names": [s.name for s in chart.sections],
        "sections_per_min": len(chart.sections) / mins,
        "parts": ",".join(sorted({t.part for t in chart.tracks})),
        "audio_offset_s": float(chart.audio_offset),
    }


def style_distance(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """Mean relative difference over the numeric features both rows have; 0 for identical rows."""
    d = []
    for k in a.keys() & b.keys():
        x, y = a[k], b[k]
        if isinstance(x, bool) or isinstance(y, bool):
            continue
        if not isinstance(x, int | float | np.floating) or not isinstance(
            y, int | float | np.floating
        ):
            continue
        if math.isnan(x) or math.isnan(y):
            continue
        scale = (abs(x) + abs(y)) / 2
        d.append(abs(x - y) / scale if scale else 0.0)
    return float(np.mean(d)) if d else 0.0


# ── Song driver ─────────────────────────────────────────────────────────────────


def _skipped(path: Path, fmt: str) -> list[str]:
    try:
        raw = path.read_bytes()
    except OSError:
        return []
    if fmt == "chart":
        raw = raw.upper()
        return sorted({n for k, n in _SKIP_MARKERS if k in raw and n != "drums_2x"})
    return sorted({n for k, n in _SKIP_MARKERS if k in raw})


def _read(folder: Path, fmt: str) -> tuple[Chart, Path]:
    from t2.charts.chart_reader import read_chart_file
    from t2.charts.midi_notes import read_midi_chart
    from t2.data.chartio import parse_song_ini

    ini = parse_song_ini(folder / "song.ini")
    cand = [("mid", "notes.mid"), ("chart", "notes.chart")]
    cand.sort(key=lambda c: c[0] != fmt)
    for f, name in cand:
        p = folder / name
        if p.exists():
            return (read_midi_chart(p, ini) if f == "mid" else read_chart_file(p, ini)), p
    raise FileNotFoundError(f"no notes.mid / notes.chart in {folder.name}")


def process_song(job: Mapping[str, Any]) -> dict[str, Any]:
    """Features of one song. `job["mode"]` is `chart` (rows + section rows) or `audio` (section 3.6 rows).

    Never raises: a failure becomes an `error` on the `_song` row so one bad file cannot stop a run.
    """
    sid = str(job["id"])
    alias = alias_of(sid)
    meta = {"id": sid, "tier": int(job.get("tier", 0)), "split": job.get("split", ""),
            "charter": job.get("charter", "")}  # fmt: skip
    song_row: dict[str, Any] = {**meta, "alias": alias, "part": "_song", "difficulty": "none"}
    try:
        chart, path = _read(Path(job["path"]), str(job.get("chart_format", "")))
        ctx = make_ctx(chart)
        if job.get("mode") in ("audio", "audio_rb"):
            from t2.style import audio_align

            stems = json.loads(job.get("stem_files") or "{}")
            onsets = {
                (t.part, t.difficulty or "none"): track_onsets(t)
                for t in chart.tracks
                if t.part in FRET_PARTS or t.part == "drums" or t.part in VOCAL_PARTS
            }
            rb = job["mode"] == "audio_rb"
            log: dict[str, Any] = {}
            aud = audio_align.audio_features(
                chart, ctx, onsets, Path(job["path"]), stems, rhythm_bass=rb, log=log
            )
            res = {"id": sid, "alias": alias, "audio": [
                {"alias": alias, "part": p, "difficulty": d, **v} for (p, d), v in aud.items()
            ]}  # fmt: skip
            if rb:  # the gate numbers, the reason a song produced nothing, and any skipped stubs
                res["log"] = log
            return res
        song_row.update(song_features(chart, ctx))
        song_row["skipped_tracks"] = ",".join(_skipped(path, chart.format or ""))
        rows = chart_rows(chart, alias, meta)
        sections = []
        for t in chart.tracks:
            for r in section_rows(t, ctx):
                sections.append({"alias": alias, **meta, **r})
        return {"id": sid, "alias": alias, "rows": [song_row, *rows], "sections": sections}
    except Exception as e:  # noqa: BLE001 - one bad song must not stop a 3,800-song run
        err = f"{type(e).__name__}: {e}"[:300]
        if job.get("mode") in ("audio", "audio_rb"):
            return {"id": sid, "alias": alias, "audio": [], "error": err}
        return {"id": sid, "alias": alias, "rows": [{**song_row, "error": err}], "sections": []}


# ── Run ─────────────────────────────────────────────────────────────────────────


def assemble(
    chart_results: list[dict[str, Any]],
    audio_results: list[dict[str, Any]],
    out: Path,
    sections_out: Path,
    rhythm_bass_results: list[dict[str, Any]] | None = None,
) -> tuple[int, int]:
    """Write `features.parquet` (+ audio columns merged on alias, part, difficulty) and the section table.

    `aud_stem_source` (bass | rhythm | none): `bass` = the `aud_*` values are from the part's own stem (the
    literal is used for every part), `rhythm` = a bass part measured on the `rhythm` stem (the S3
    rhythm-as-bass fallback, `rhythm_bass_results`; it only fills rows that have no own-stem result),
    `none` = no `aud_*` values."""
    import pandas as pd

    df = pd.DataFrame([r for res in chart_results for r in res.get("rows", [])])
    aud = pd.DataFrame([r for res in audio_results for r in res.get("audio", [])])
    if len(aud):
        df = df.merge(aud, on=["alias", "part", "difficulty"], how="left")
    if "aud_stem" not in df.columns:
        df["aud_stem"] = None
    df["aud_stem_source"] = np.where(df["aud_stem"].notna(), "bass", "none")
    rb = pd.DataFrame([r for res in rhythm_bass_results or [] for r in res.get("audio", [])])
    if len(rb):
        keys = ["alias", "part", "difficulty"]
        df = df.merge(rb, on=keys, how="left", suffixes=("", "__rb"))
        fill = df["aud_stem"].isna() & df["aud_stem__rb"].notna()
        for c in [c for c in df.columns if c.endswith("__rb")]:
            base = c[: -len("__rb")]
            df.loc[fill, base] = df.loc[fill, c]
        df = df.drop(columns=[c for c in df.columns if c.endswith("__rb")])
        df["aud_stem_source"] = np.where(fill, "rhythm", df["aud_stem_source"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    sec = pd.DataFrame([r for res in chart_results for r in res.get("sections", [])])
    sec.to_parquet(sections_out, index=False)
    return len(df), len(sec)


def build_jobs(
    gold_path: Path, index_path: Path, *, tier: int | None, limit: int | None, mode: str,
    stems_only: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    import pandas as pd

    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    idx = pd.read_parquet(index_path).set_index("id")
    jobs = []
    for s in gold:
        if tier is not None and s["tier"] != tier:
            continue
        if s["id"] not in idx.index:
            continue
        r = idx.loc[s["id"]]
        if stems_only and not bool(r["has_separate_stems"]):
            continue
        jobs.append({"id": s["id"], "path": str(r["path"]), "chart_format": str(r["chart_format"]),
                     "tier": s["tier"], "split": s["split"], "charter": s["charter"],
                     "stem_files": str(r["stem_files"]), "mode": mode})  # fmt: skip
    return jobs[:limit] if limit else jobs


def run_measure(
    *, out_dir: Path | None = None, tier: int | None = None, limit: int | None = None,
    audio: bool = False, workers: int | None = None, resume: bool = True,
    rhythm_bass: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """`t2 style measure`: chart features for the gold set; with `audio`, section 3.6 on songs with stems.

    `rhythm_bass` (S3): measure only the bass part of songs that chart bass (and no rhythm part) and ship a
    `rhythm` stem, against that stem when `audio_align.audio_features(rhythm_bass=True)`'s gate passes. Its
    own resume cache is `features-cache/audio-rhythm-bass.jsonl`; `audio.jsonl` is never written. Whatever
    that cache holds is merged into `features.parquet` on every run (see `assemble`)."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    from t2 import config
    from t2.emit import emit

    out_dir = out_dir or config.data_root() / "style"
    cache = out_dir / "features-cache"
    cache.mkdir(parents=True, exist_ok=True)
    gold = config.data_root() / "style" / "gold-set.json"
    index = config.data_root() / "datasets" / "ch-index.parquet"
    workers = workers or max(1, (os.cpu_count() or 2) - 2)

    def stage(mode: str, only: set[str] | None = None) -> list[dict[str, Any]]:
        jobs = build_jobs(gold, index, tier=tier, limit=None, mode=mode, stems_only=mode != "chart")
        if only is not None:
            jobs = [j for j in jobs if j["id"] in only]
        if limit:
            jobs = jobs[:limit]
        path = cache / ("audio-rhythm-bass" if mode == "audio_rb" else mode)
        path = path.with_name(path.name + ".jsonl")
        done: dict[str, dict[str, Any]] = {}
        if resume and path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    done[d["id"]] = d
        todo = [j for j in jobs if j["id"] not in done]
        emit(
            type="progress",
            command=f"style measure {mode}",
            total=len(jobs),
            cached=len(done),
            todo=len(todo),
        )
        with path.open("a", encoding="utf-8") as fh, ProcessPoolExecutor(workers) as pool:
            for n, res in enumerate(pool.map(process_song, todo, chunksize=2), 1):
                fh.write(json.dumps(res) + "\n")
                done[res["id"]] = res
                if n % (20 if mode == "audio_rb" else 200) == 0:
                    fh.flush()
                    emit(type="progress", command=f"style measure {mode}", done=n, of=len(todo))
        wanted = {j["id"] for j in jobs}
        return [d for i, d in done.items() if i in wanted]

    chart_res = stage("chart")
    audio_res = stage("audio") if audio else []
    if not audio:  # keep audio columns from an earlier `--audio` run
        ap = cache / "audio.jsonl"
        if ap.exists():
            audio_res = [
                json.loads(x) for x in ap.read_text(encoding="utf-8").splitlines() if x.strip()
            ]
    rb_res: list[dict[str, Any]] = []
    if rhythm_bass:
        parts: dict[str, set[str]] = {}
        for r in chart_res:
            parts[r["id"]] = {row["part"] for row in r["rows"]}
        rb_res = stage(
            "audio_rb", {i for i, p in parts.items() if "bass" in p and "rhythm" not in p}
        )
    else:  # keep the fallback rows from an earlier `--rhythm-bass` run
        rp = cache / "audio-rhythm-bass.jsonl"
        if rp.exists():
            rb_res = [
                json.loads(x) for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()
            ]
    n_rows, n_sec = assemble(
        chart_res, audio_res, out_dir / "features.parquet", out_dir / "features-sections.parquet",
        rb_res,
    )  # fmt: skip
    errors = sum(1 for r in chart_res if r["rows"][0].get("error"))
    emit(
        type="done",
        command="style measure",
        songs=len(chart_res),
        rows=n_rows,
        section_rows=n_sec,
        errors=errors,
    )
    return {"songs": len(chart_res), "rows": n_rows, "errors": errors}


def register(ss: Any) -> None:
    """Add `t2 style measure` to the `style` sub-parser."""
    p = ss.add_parser("measure", help="extract chart features -> T2_DATA/style/features.parquet")
    p.add_argument("--out", type=Path, default=None, help="default T2_DATA/style")
    p.add_argument(
        "--tier", type=int, default=None, help="only this tier (default: whole gold set)"
    )
    p.add_argument("--limit", type=int, default=None, help="first N songs (smoke runs)")
    p.add_argument(
        "--audio", action="store_true", help="also run section 3.6 on songs with stems (CPU)"
    )
    p.add_argument(
        "--rhythm-bass", action="store_true",
        help="also measure bass charts against the `rhythm` stem where the S3 gate allows (CPU)",
    )  # fmt: skip
    p.add_argument("--workers", type=int, default=None, help="default: CPU count - 2")
    p.add_argument("--no-resume", action="store_true", help="ignore the cache and redo every song")
    p.set_defaults(func=_cmd)


def _cmd(args: Any) -> int:
    run_measure(out_dir=args.out, tier=args.tier, limit=args.limit, audio=args.audio,
                workers=args.workers, resume=not args.no_resume,
                rhythm_bass=args.rhythm_bass)  # fmt: skip
    return 0
