"""The `gameplay` stage (T17f, SPEC F3.2 A2): sections, star power, drum fills and `[end]`.

`add_gameplay(chart, analysis, prior)` takes the finished chart of `builder.build_chart` and returns a
copy with gameplay structure added. It is pure and places structure only: no note, hit, lyric or phrase is
moved, added or removed. It replaces any star power, fill or Big Rock Ending span already on a track, so
STRUM's `chart_enhancer` placement never reaches our chart.

`prior` is the `gameplay` block of S4c's `priors.json`, read through `priors.lookup` with the song's tempo
bin (thin slices fall back to the pooled numbers).

- **Sections:** `analysis.json` sections, moved to the nearest bar line; one shorter than the prior's 10th
  percentile is merged into its neighbour. Long sections are not split.
- **Star power:** dynamic programming picks the phrases that meet the prior's rate, length and gap.
  Candidates are one or two bars on every bar line (guitar and bass prefer ones ending on a sustain);
  for vocals they are the vocal phrases themselves, because a star power marker that cuts a sung phrase
  cannot be scored. None in the last 8 measures.
- **Drum fills:** one measure ending on a downbeat hit, only after the second drum phrase (half meter),
  never over or touching star power, a roll, a swell or a solo; spacing from the prior.
- **Big Rock Ending:** off unless `GameplaySettings.big_rock_ending`.
"""

from __future__ import annotations

import bisect
import itertools
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from t2.schema.analysis import AnalysisFile
from t2.schema.events import Chart, Section, Span, SpanKind, TextEvent, Track
from t2.style import bins, features, priors

#: No star power phrase starts within this many measures of the last note (pub.sp.all.not_near_end).
END_MEASURES = 8
#: Phrases needed before the first fill: each gives a quarter of the meter, activation needs half.
PHRASES_BEFORE_FILL = 2
_REPLACED = (SpanKind.STAR_POWER, SpanKind.FILL, SpanKind.BIG_ROCK_ENDING)
_FILL_BLOCKERS = (SpanKind.ROLL, SpanKind.SWELL, SpanKind.SOLO, SpanKind.BIG_ROCK_ENDING)


@dataclass(frozen=True, slots=True)
class GameplaySettings:
    big_rock_ending: bool = False


@dataclass(slots=True)
class GameplayReport:
    tempo_bin: str
    sections: int
    sections_merged: int
    #: part -> phrases placed (drums also has `drums_fills`).
    counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _Cand:
    start: int
    end: int
    cost: float = 0.0


def bar_ticks(chart: Chart, last_tick: int) -> list[int]:
    """Every bar line from tick 0 to the first one at or after `last_tick`."""
    res = chart.tempo.resolution
    sigs = sorted((s.tick or 0, res * 4 * s.numerator // s.denominator)
                  for s in chart.tempo.time_signatures) or [(0, res * 4)]  # fmt: skip
    out, tick, i = [0], 0, 0
    while tick < last_tick:
        while i + 1 < len(sigs) and sigs[i + 1][0] <= tick:
            i += 1
        tick += sigs[i][1]
        out.append(tick)
    return out


def _last_tick(chart: Chart) -> int:
    ends = [0]
    for t in chart.tracks:
        ends += [n.tick_end if n.tick_end is not None else n.tick for n in t.notes]
        ends += [h.tick for h in t.hits]
    return max(ends)


# ── Dynamic programming ─────────────────────────────────────────────────────────


def select(
    cands: Sequence[_Cand],
    maximum: int,
    pair_cost: Callable[[_Cand, _Cand], float | None],
    head_cost: Callable[[_Cand], float],
    tail_cost: Callable[[_Cand], float],
    count_cost: Callable[[int], float],
) -> list[_Cand]:
    """The chain of candidates with the lowest total cost: node costs, `pair_cost` of neighbours (None:
    they may not follow each other), the two ends and `count_cost` of the chain's length."""
    cands = sorted(cands, key=lambda c: (c.start, c.end))
    if not cands or maximum < 1:
        return []
    links: list[list[tuple[int, float]]] = []
    for j, b in enumerate(cands):
        row = []
        for i in range(j):
            if cands[i].end <= b.start and (c := pair_cost(cands[i], b)) is not None:
                row.append((i, c))
        links.append(row)
    cost = [head_cost(c) + c.cost for c in cands]
    back: list[list[int]] = [[-1] * len(cands)]
    best: tuple[float, int, int] | None = None
    for k in range(1, maximum + 1):
        for j, v in enumerate(cost):
            if v < math.inf:
                total = v + tail_cost(cands[j]) + count_cost(k)
                if best is None or total < best[0]:
                    best = (total, k, j)
        nxt, prev = [math.inf] * len(cands), [-1] * len(cands)
        for j, row in enumerate(links):
            for i, c in row:
                v = cost[i] + c + cands[j].cost
                if v < nxt[j]:
                    nxt[j], prev[j] = v, i
        cost = nxt
        back.append(prev)
    if best is None:
        return []
    _, k, j = best
    out = []
    while k:
        out.append(cands[j])
        j = back[k - 1][j]
        k -= 1
    return out[::-1]


# ── Prior access ────────────────────────────────────────────────────────────────


class _Prior:
    def __init__(self, gameplay: Mapping[str, Any], tempo: str):
        self.gameplay, self.tempo = gameplay, tempo

    def pooled_p90(self, part: str, feature: str) -> float:
        entry = self.gameplay.get(part) or self.gameplay["guitar"]
        return priors.lookup(entry, feature)["stats"][priors.STATS.index("p90")]

    def stats(self, part: str, feature: str) -> tuple[float, float, float]:
        """(p10, p50, p90); guitar's numbers for a part the prior has none for."""
        entry = self.gameplay.get(part) or self.gameplay["guitar"]
        s = priors.lookup(entry, feature, tempo=self.tempo)["stats"]
        if s is None:
            raise ValueError(f"the gameplay prior has no {part}.{feature}")
        named = dict(zip(priors.STATS, s, strict=True))
        return named["p10"], named["p50"], named["p90"]


def _off(value: float, stats: tuple[float, float, float], floor: float) -> float:
    """Squared distance from the median, in units of the 10th-90th percentile width."""
    return ((value - stats[1]) / max(stats[2] - stats[0], floor)) ** 2


# ── Sections ────────────────────────────────────────────────────────────────────


def place_sections(
    chart: Chart, analysis: AnalysisFile, min_beats: float
) -> tuple[list[Section], int]:
    """Analysis sections on bar lines, short ones merged; returns (sections, how many were merged)."""
    res = chart.tempo.resolution
    found = analysis.song.sections
    raw = found.value if found.status == "ok" and found.value else []
    last = _last_tick(chart)
    bars = bar_ticks(chart, last)
    starts: list[tuple[int, str]] = []
    merged = 0
    for s in sorted(raw, key=lambda s: s.start):
        tick = max(chart.tempo.tick_at(s.start), 0)
        i = bisect.bisect_left(bars, tick)
        tick = min(bars[max(i - 1, 0) : i + 1], key=lambda b: abs(b - tick))
        name = s.name.replace("[", "").replace("]", "").strip()
        if not name or tick >= last:
            continue
        if starts and tick - starts[-1][0] < min_beats * res:
            merged += 1  # the earlier section is too short: it takes this one in
            continue
        starts.append((tick, name))
    if len(starts) > 1 and last - starts[-1][0] < min_beats * res:
        starts.pop()
        merged += 1
    return [Section(start=chart.tempo.seconds_at(t), name=n, tick=t) for t, n in starts], merged


# ── Fill grid ─────────────────────────────────────────────────────────────────────


def fill_grid(track: Track, bars: list[int], res: int, prior: _Prior) -> tuple[int, int]:
    """(step, phase) in bars: the evenly spaced measures, at the prior's fill spacing, whose following
    downbeat has the most hits. Drum star power keeps off them so that fills can sit that far apart."""
    bar_beats = (bars[1] - bars[0]) / res
    step = max(round(prior.stats("drums", "fill_spacing_beats")[1] / bar_beats), 2)
    hits = {h.tick for h in track.hits}
    return step, max(range(step), key=lambda p: sum(b in hits for b in bars[p + 1 :: step]))


# ── Star power ──────────────────────────────────────────────────────────────────


def _onsets(track: Track, res: int) -> dict[int, bool]:
    """onset tick -> does any gem there have a sustain (longer than the track's sustain cutoff)."""
    cutoff = int(track.settings.get("sustain_cutoff_ticks", res // 3 + 1))
    out: dict[int, bool] = {}
    for h in track.hits:
        out.setdefault(h.tick, False)
    for n in track.notes:
        out[n.tick] = out.get(n.tick, False) or (n.tick_end or n.tick) - n.tick > cutoff
    return out


def _bar_candidates(
    track: Track, bars: list[int], res: int, prior: _Prior, sections: set[int], limit: int
) -> list[_Cand]:
    onsets = _onsets(track, res)
    ticks = sorted(onsets)
    length = prior.stats(track.part, "sp_len_beats")
    grid = fill_grid(track, bars, res, prior) if track.part == "drums" else None
    out = []
    for i, start in enumerate(bars):
        for span in (1, 2):
            if i + span >= len(bars) or start > limit:
                continue
            end = bars[i + span]
            inside = ticks[bisect.bisect_left(ticks, start) : bisect.bisect_left(ticks, end)]
            if not inside:
                continue
            cost = _off((end - start) / res, length, 2.0)
            cost += 0.5 if len(inside) < 2 else 0.0
            cost += 0.2 if inside[0] - start > res * 0.125 else 0.0  # first note off the downbeat
            cost -= 0.05 if start in sections else 0.0
            if track.part in ("guitar", "bass") and not onsets[inside[-1]]:
                cost += 1.0
            if track.part == "keys" and onsets[inside[-1]]:  # mostly held: not every phrase
                cost += 0.3
            # a phrase over or touching a grid measure takes a fill away
            if grid and any(k % grid[0] == grid[1] for k in range(i - 1, i + span + 1)):
                cost += 1.0
            out.append(_Cand(start, end, cost))
    return out


def _phrase_candidates(track: Track, res: int, prior: _Prior, limit: int) -> list[_Cand]:
    """Vocal phrases that hold at least one note."""
    ticks = sorted(n.tick for n in track.notes)
    length = prior.stats(track.part, "sp_len_beats")
    return [
        _Cand(s.tick, s.tick_end, _off((s.tick_end - s.tick) / res, length, 2.0))
        for s in track.spans
        if s.kind == SpanKind.PHRASE
        and s.tick <= limit
        and bisect.bisect_left(ticks, s.tick_end) > bisect.bisect_left(ticks, s.tick)
    ]


def place_star_power(
    track: Track,
    bars: list[int],
    res: int,
    minutes: float,
    prior: _Prior,
    sections: set[int],
    end_tick: int,
) -> list[tuple[int, int]]:
    """Star power phrases (start, end ticks) for one Expert track."""
    limit = bars[max(bisect.bisect_left(bars, end_tick) - END_MEASURES - 1, 0)]
    if track.part == "vocals":
        cands = _phrase_candidates(track, res, prior, limit)
        min_gap = res
    else:
        cands = _bar_candidates(track, bars, res, prior, sections, limit)
        min_gap = bars[1] - bars[0]
    rate = prior.stats(track.part, "sp_per_min")
    gap = prior.stats(track.part, "sp_gap_beats")

    def pair(a: _Cand, b: _Cand) -> float | None:
        g = b.start - a.end
        return None if g < min_gap else _off(g / res, gap, 4.0)

    def head(c: _Cand) -> float:
        return max(c.start / res - gap[1], 0.0) ** 2 / max(gap[2] - gap[0], 4.0) ** 2

    def tail(c: _Cand) -> float:
        return max((limit - c.end) / res - gap[1], 0.0) ** 2 / max(gap[2] - gap[0], 4.0) ** 2

    # stay under the all-tempo 90th percentile too, when the tempo slice allows it
    top = prior.pooled_p90(track.part, "sp_per_min")
    top = min(rate[2], top) if top >= rate[0] else rate[2]
    most = max(math.floor(top * minutes), PHRASES_BEFORE_FILL)
    target = min(max(round(rate[1] * minutes), PHRASES_BEFORE_FILL), most)
    picked = select(
        cands,
        most,
        pair,
        head,
        tail,
        count_cost=lambda k: 0.5 * abs(k - target),
    )
    return [(c.start, c.end) for c in picked]


# ── Drum fills ──────────────────────────────────────────────────────────────────


def place_fills(
    track: Track,
    star_power: list[tuple[int, int]],
    bars: list[int],
    res: int,
    minutes: float,
    prior: _Prior,
) -> list[tuple[int, int]]:
    """One-measure fills ending on a downbeat hit, after the second phrase, clear of star power."""
    if len(star_power) < PHRASES_BEFORE_FILL:
        return []
    earliest = star_power[PHRASES_BEFORE_FILL - 1][1]
    blocked = [(s.tick, s.tick_end) for s in track.spans if s.kind in _FILL_BLOCKERS]
    blocked += star_power
    hits = {h.tick for h in track.hits}
    after = prior.stats("drums", "fill_after_sp_beats")
    spacing = prior.stats("drums", "fill_spacing_beats")
    rate = prior.stats("drums", "fill_per_min")
    ends = sorted(e for _, e in star_power)
    cands = []
    for start, end in itertools.pairwise(bars):
        if start <= earliest or end not in hits:
            continue
        if any(s <= end and start <= e for s, e in blocked):  # over or touching
            continue
        since = (start - ends[bisect.bisect_right(ends, start) - 1]) / res
        cands.append(_Cand(start, end, 0.25 * _off(since, after, 4.0)))

    def pair(a: _Cand, b: _Cand) -> float | None:
        return None if b.start <= a.end else _off((b.start - a.start) / res, spacing, 4.0)

    def head(c: _Cand) -> float:
        return max((c.start - earliest) / res - after[1], 0.0) ** 2 / 64.0

    def tail(c: _Cand) -> float:
        return max((bars[-1] - c.end) / res - spacing[1], 0.0) ** 2 / 64.0

    # only a shortfall under the 10th percentile rate costs: above it the spacing decides the number
    fewest = math.ceil(rate[0] * minutes)
    picked = select(
        cands,
        math.floor(rate[2] * minutes),
        pair,
        head,
        tail,
        count_cost=lambda k: 2.0 * max(fewest - k, 0),
    )
    return [(c.start, c.end) for c in picked]


# ── Whole chart ─────────────────────────────────────────────────────────────────


def add_gameplay(
    chart: Chart,
    analysis: AnalysisFile,
    gameplay_prior: Mapping[str, Any],
    settings: GameplaySettings | None = None,
) -> tuple[Chart, GameplayReport]:
    """A copy of `chart` with sections, star power, drum fills and `[end]` (module docstring)."""
    settings = settings or GameplaySettings()
    res = chart.tempo.resolution
    last = _last_tick(chart)
    duration = max(analysis.source.duration, chart.tempo.seconds_at(last))
    minutes = duration / 60.0
    tempo = bins.tempo_bin(features.make_ctx(chart).bpm_median, bins.load_bins())
    prior = _Prior(gameplay_prior, tempo)
    bars = bar_ticks(chart, last + res)

    song = priors.lookup(gameplay_prior["song"], "section_min_beats", tempo=tempo)["stats"]
    sections, merged = place_sections(chart, analysis, song[priors.STATS.index("p10")])
    report = GameplayReport(tempo_bin=tempo, sections=len(sections), sections_merged=merged)

    def span(kind: SpanKind, start: int, end: int) -> Span:
        return Span(kind, chart.tempo.seconds_at(start), chart.tempo.seconds_at(end),
                    tick=start, tick_end=end)  # fmt: skip

    end_tick, bre = last, None
    events = [e for e in chart.events if e.text.strip("[] ").lower() not in ("end", "coda")]
    if settings.big_rock_ending:
        i = max(bisect.bisect_left(bars, last) - 2, 0)
        bre = (bars[i], bars[-1])
        end_tick = bre[0]
        events.append(TextEvent(time=chart.tempo.seconds_at(bre[0]), text="[coda]", tick=bre[0]))

    section_ticks = {s.tick for s in sections}
    placed: dict[str, list[Span]] = {}
    # one plan per part, from its Expert track (vocals: no difficulty), applied to every difficulty
    for t in chart.tracks:
        if t.difficulty not in ("expert", None) or t.part in placed:
            continue
        clean = replace(t, spans=[s for s in t.spans if s.kind not in _REPLACED])
        sp = place_star_power(clean, bars, res, minutes, prior, section_ticks, end_tick)
        spans = [span(SpanKind.STAR_POWER, a, b) for a, b in sp]
        report.counts[t.part] = len(sp)
        if len(sp) < PHRASES_BEFORE_FILL:
            report.notes.append(f"{t.part}: only {len(sp)} star power phrase(s) could be placed")
        if t.part == "drums":
            fills = place_fills(clean, sp, [b for b in bars if b <= end_tick], res, minutes, prior)
            spans += [span(SpanKind.FILL, a, b) for a, b in fills]
            report.counts["drums_fills"] = len(fills)
        if bre and t.part != "vocals":
            spans.append(span(SpanKind.BIG_ROCK_ENDING, *bre))
        placed[t.part] = spans

    tracks = [
        replace(
            t,
            spans=sorted(
                [s for s in t.spans if s.kind not in _REPLACED] + placed.get(t.part, []),
                key=lambda s: (s.tick, s.tick_end),
            ),
        )
        for t in chart.tracks
    ]
    end = max(last + res, chart.tempo.tick_at(duration), bre[1] if bre else 0)
    events.append(TextEvent(time=chart.tempo.seconds_at(end), text="[end]", tick=end))
    return replace(chart, tracks=tracks, sections=sections, events=events), report


# ── CHOpt (AC13, second half) ───────────────────────────────────────────────────

#: Our part -> CHOpt `--instrument`. CHOpt has no vocals.
CHOPT_PARTS = {"guitar": "guitar", "bass": "bass", "keys": "keys", "drums": "drums"}


def run_chopt(
    mid: Path, parts: Sequence[str], exe: Path | None, *, timeout: float = 300.0
) -> dict[str, str]:
    """part -> "ok" / "failed: ..." / "not checked: ..." from the CHOpt command line at `exe`.

    CHOpt is not shipped or downloaded; without a configured path every part is "not checked". "ok" means
    CHOpt exited 0 on the part's Expert chart.
    """
    out = {}
    for part in parts:
        if exe is None:
            out[part] = "not checked: no CHOpt path configured"
        elif part not in CHOPT_PARTS:
            out[part] = "not checked: CHOpt has no such instrument"
        else:
            cmd = [str(exe), "-f", str(mid), "-i", CHOPT_PARTS[part], "-d", "expert", "--no-image"]
            try:
                p = subprocess.run(
                    cmd, check=False, capture_output=True, text=True, errors="replace",
                    timeout=timeout,
                )  # fmt: skip
                detail = (p.stderr or p.stdout or "").strip()[:200]
                out[part] = "ok" if p.returncode == 0 else f"failed: {detail}"
            except (OSError, subprocess.TimeoutExpired) as e:
                out[part] = f"failed: {e}"
    return out
