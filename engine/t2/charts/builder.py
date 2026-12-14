"""The chart builder interface (T17a): `analysis.json` to an Expert `Chart`, one builder per part.

Every instrument follows the same contract, so T17d (bass, drums, keys, vocals), T17f (gameplay) and T18
(difficulties, review flags) plug in without knowing each other:

1. `build_chart(analysis, builders, settings)` makes **one** tick tempo map for the song (`chart_tempo`), wraps
   it with the analysis in a `BuildContext`, and calls each builder's `build(ctx)`.
2. A builder (`PartBuilder`) reads only its own `analysis.parts[...]` entry plus song-level fields through
   the context, and returns a `BuildResult`: one Expert `Track` (or None when its part is missing or
   failed), review flags (`ReviewSpan`s on chart time, target `chart.<part>.expert`), counts of every
   change it made against the detector output (`log`), and plain-language notes.
3. Builders are pure: same analysis and settings, same chart. No randomness, no file I/O, no model calls.
4. Tracks carry the encoding settings they were written for in `Track.settings` (`hopo_threshold_ticks`,
   `sustain_cutoff_ticks`, `drum_type`, ...), and `ChartSettings.ini_fields()` gives the matching
   `song.ini` keys, so `midi_write` (T17b), `song_folder` (T17c) and the game all read the same thing.
5. Gameplay structure (sections, star power, fills, `[end]`) is not a builder's job: T17f adds it to
   the finished `Chart`. Lower difficulties are T18's.

Vocals have no difficulty levels: their track keeps `difficulty=None` (as S2 reads `PART VOCALS`) and
their review flags target `chart.vocals`.

Time: tick 0 is audio time 0 (song.ini `delay` 0, as `song_folder` writes), so `Chart` seconds are audio
seconds. `chart_tempo` adds a one-beat lead-in tempo (audio 0 to the first detected grid beat) so every
detected beat is a whole-beat tick, instead of shifting the chart with `delay`. The lead-in is short
(under one beat of audio), so its tempo is at or above the song's and can be very fast; no note is
expected there.

`check_published` runs the complete rule file (`t2/charts/rules/complete.yaml`, S4d: published and mined
rules with Aaron's answered severities) on a chart with the same engine S4b mined with, and is the T17
"no error from the published rules" check.
"""

from __future__ import annotations

import bisect
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from t2.schema.analysis import AnalysisFile, ReviewSpan
from t2.schema.events import Chart, Part, TempoChange, TempoMap, TimeSignature, Track

#: Ticks per quarter note of every generated chart (Rock Band / Clone Hero `.mid` standard).
RESOLUTION = 480


@dataclass(frozen=True, slots=True)
class ChartSettings:
    """Encoding settings a generated chart is written for (song.ini keys, CH format docs).

    `hopo_frequency` is song.ini's natural-HOPO threshold in ticks; unset, Clone Hero uses 1/3 beat + 1
    tick, or 1/2 beat + 1 tick with `eighthnote_hopo` (the same rule `midi_notes._fret_settings` reads).
    The sustain cutoff is the `.mid` default (1/3 beat + 1 tick): a written length at or under it is no
    sustain.
    """

    resolution: int = RESOLUTION
    hopo_frequency: int | None = None
    eighthnote_hopo: bool = False

    @property
    def hopo_threshold(self) -> int:
        if self.hopo_frequency is not None:
            return int(self.hopo_frequency)
        return 1 + self.resolution // (2 if self.eighthnote_hopo else 3)

    @property
    def sustain_cutoff(self) -> int:
        return self.resolution // 3 + 1

    def ini_fields(self) -> dict[str, object]:
        """`song_folder.write_song_folder` keyword arguments: the threshold is always written explicitly,
        so a game with another default reads the chart's HOPOs the same way."""
        return {
            "hopo_frequency": self.hopo_threshold,
            "eighthnote_hopo": True if self.eighthnote_hopo else None,
        }

    def ini_strings(self) -> dict[str, str]:
        """The same as `read_midi_chart` wants them (song.ini values as strings)."""
        return {k: str(v) for k, v in self.ini_fields().items() if v is not None}


@dataclass(slots=True)
class BuildContext:
    """What every builder may read: the analysis, the song's chart tempo map and the settings."""

    analysis: AnalysisFile
    tempo: TempoMap
    settings: ChartSettings = field(default_factory=ChartSettings)

    @property
    def res(self) -> int:
        return self.tempo.resolution or RESOLUTION

    def tick_float(self, seconds: float) -> float:
        """Fractional tick at audio time `seconds` (for quantising; `TempoMap.tick_at` rounds)."""
        ticks, secs, spt = self.tempo._anchors()
        i = max(bisect.bisect_right(secs, seconds) - 1, 0)
        return ticks[i] + (seconds - secs[i]) / spt[i]

    def song_bpm(self) -> float:
        """Median tempo of the map, weighted by duration up to the source's end (S3's `song_bpm`)."""
        end = max(self.analysis.source.duration, self.tempo.tempos[-1].time + 1e-3)
        spans = sorted(
            (c.bpm, nxt - c.time)
            for c, nxt in zip(
                self.tempo.tempos, [c.time for c in self.tempo.tempos[1:]] + [end], strict=True
            )
        )
        half, acc = sum(d for _, d in spans) / 2, 0.0
        for bpm, d in spans:
            acc += d
            if acc >= half:
                return bpm
        return spans[-1][0]

    def seconds(self, tick: int) -> float:
        return self.tempo.seconds_at(tick)

    def ticks_before(self, tick: int, ms: float) -> int:
        """Ticks that span at least `ms` milliseconds ending at `tick` (rounded up, plus one tick so
        float rounding never brings a gap under `ms`)."""
        return math.ceil(tick - self.tick_float(self.seconds(tick) - ms / 1000.0) - 1e-9) + 1


@dataclass(slots=True)
class BuildResult:
    """One builder's output (module docstring, point 2)."""

    part: Part
    track: Track | None
    flags: list[ReviewSpan] = field(default_factory=list)
    log: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


class PartBuilder(Protocol):
    """The interface every instrument builder follows (T17a guitar; T17d bass, drums, keys, vocals)."""

    #: The `analysis.parts` key the builder reads and the `Track.part` it writes.
    part: Part

    def build(self, ctx: BuildContext) -> BuildResult: ...


# ── Tempo map ───────────────────────────────────────────────────────────────────


def _round_to(value: float, step: int) -> int:
    return round(value / step) * step


def chart_tempo(analysis: AnalysisFile, resolution: int = RESOLUTION) -> TempoMap:
    """A tick-bearing tempo map with tick 0 at audio time 0 (module docstring).

    Source: `song.tempo` when ok, else the first `tempo_bpm` (and `phase_offset_ms`) a STRUM part
    detector recorded, else 120 BPM. Each later tempo change is put on the nearest 1/16 note and the
    segment before it gets the tempo that lands it exactly on its detected time, so ticks never drift
    from audio. Time signatures are moved to the nearest measure start of the one before them; a pickup
    signature at tick 0 makes the first detected one start a measure.
    """
    res = resolution
    src = analysis.song.tempo.value if analysis.song.tempo.status == "ok" else None
    if src is not None and src.tempos:
        events = sorted((float(c.time), float(c.bpm)) for c in src.tempos)
        sigs = sorted(src.time_signatures, key=lambda s: s.time)
    else:
        events = [(0.0, 120.0)]
        for det in analysis.parts.values():
            s = det.by.settings if det.status == "ok" else {}
            if "tempo_bpm" in s:
                events = [(float(s.get("phase_offset_ms", 0.0)) / 1000.0, float(s["tempo_bpm"]))]
                break
        sigs = []
    t0, bpm0 = events[0]
    spb = 60.0 / bpm0
    first = t0 - math.floor(t0 / spb + 1e-9) * spb  # first grid beat at or after audio 0
    if first < 1e-3:
        lead, grid0, changes = 0, 0.0, [TempoChange(time=0.0, bpm=bpm0, tick=0)]
    else:  # one lead-in beat from audio 0 to the first grid beat (faster than the song, never slower)
        lead, grid0 = 1, first
        changes = [
            TempoChange(time=0.0, bpm=60.0 / first, tick=0),
            TempoChange(time=first, bpm=bpm0, tick=res),
        ]
    last_t, last_tick = changes[-1].time, changes[-1].tick
    for t, bpm in events[1:]:
        if t <= last_t:
            continue
        tick = last_tick + max(
            _round_to((t - last_t) * changes[-1].bpm / 60.0 * res, res // 4), res // 4
        )
        changes[-1].bpm = (tick - last_tick) / res * 60.0 / (t - last_t)
        changes.append(TempoChange(time=t, bpm=bpm, tick=tick))
        last_t, last_tick = t, tick
    tm = TempoMap(tempos=changes, resolution=res)

    out_sigs: list[TimeSignature] = []
    for s in sigs:
        if s.time < grid0 - 1e-6:  # before the grid (a negative-time map): its next downbeat on it
            tick = lead * res - round((grid0 - s.time) / spb) * res
            measure = s.numerator * res * 4 // s.denominator
            tick += -(-(lead * res - tick) // measure) * measure
        else:
            tick = max(_round_to(tm.tick_at(s.time), res), 0)
        if out_sigs:
            prev = out_sigs[-1]
            measure = prev.numerator * res * 4 // prev.denominator
            tick = prev.tick + max(_round_to(tick - prev.tick, measure), measure)
        elif tick > 0:
            pickup = (tick // res) % s.numerator
            if pickup:
                out_sigs.append(TimeSignature(time=0.0, numerator=pickup, denominator=4, tick=0))
            else:
                tick = 0
        if out_sigs and out_sigs[-1].tick == tick:
            out_sigs.pop()
        out_sigs.append(
            TimeSignature(time=0.0, numerator=s.numerator, denominator=s.denominator, tick=tick)
        )
    if not out_sigs or out_sigs[0].tick != 0:
        out_sigs.insert(0, TimeSignature(time=0.0, numerator=4, denominator=4, tick=0))
    for s in out_sigs:
        s.time = tm.seconds_at(s.tick)
    tm.time_signatures = out_sigs
    return tm


# ── Shared helpers for builders ─────────────────────────────────────────────────


def snap_onsets(raw: Sequence[float], res: int, grids: Sequence[int] | None = None) -> list[int]:
    """Snap fractional ticks to a grid chosen per beat: the grid (default 1/16 note, then 1/8 triplet)
    with the smallest total distance for the onsets in that beat, first grid on a tie. One grid per beat
    keeps 16ths and triplets from mixing into 1/12-beat gaps."""
    grids = tuple(grids or (res // 4, res // 3))
    by_beat: dict[int, list[int]] = {}
    for i, r in enumerate(raw):
        by_beat.setdefault(math.floor(r / res), []).append(i)
    out = [0] * len(raw)
    for idx in by_beat.values():

        def cost(g: int, idx=idx) -> float:
            return sum(abs(raw[i] - round(raw[i] / g) * g) for i in idx)

        g = min(grids, key=cost)
        for i in idx:
            out[i] = max(round(raw[i] / g) * g, 0)
    return out


def merge_spans(
    times: Iterable[float],
    *,
    target: str,
    detector: str,
    flag: str,
    message: str,
    join_s: float = 2.0,
    pad_s: float = 0.25,
    scores: Mapping[float, float] | None = None,
) -> list[ReviewSpan]:
    """Review spans covering `times`, joining points closer than `join_s` (score: the lowest inside)."""
    out: list[ReviewSpan] = []
    for t in sorted(set(times)):
        s = (scores or {}).get(t)
        if out and t - pad_s - out[-1].end <= join_s - 2 * pad_s:
            out[-1].end = t + pad_s
            if s is not None:
                out[-1].score = s if out[-1].score is None else min(out[-1].score, s)
        else:
            out.append(
                ReviewSpan(
                    target=target,
                    start=max(t - pad_s, 0.0),
                    end=t + pad_s,
                    detector=detector,
                    score=s,
                    flags=(flag,),
                    message=message,
                )
            )
    return out


def low_confidence_spans(
    conf: Mapping[float, float | None], share: float, *, target: str, detector: str
) -> list[ReviewSpan]:
    """Spans over the onsets (`time -> confidence`) in the song's least-confident `share`."""
    known = sorted(c for c in conf.values() if c is not None)
    if not known:
        return []
    cut = known[max(int(share * len(known)) - 1, 0)]
    low = {t: c for t, c in conf.items() if c is not None and c <= cut}
    return merge_spans(
        low,
        target=target,
        detector=detector,
        flag="low_confidence",
        message=f"onset confidence in the song's lowest {share:.0%} (<= {cut:.3f})",
        scores=low,
    )


# ── Whole chart ─────────────────────────────────────────────────────────────────


def build_chart(
    analysis: AnalysisFile,
    builders: Sequence[PartBuilder],
    settings: ChartSettings | None = None,
) -> tuple[Chart, list[BuildResult]]:
    """Run `builders` on one tempo map; the chart holds every non-empty Expert track."""
    settings = settings or ChartSettings()
    ctx = BuildContext(analysis, chart_tempo(analysis, settings.resolution), settings)
    results = [b.build(ctx) for b in builders]
    meta = {k: str(v) for k, v in settings.ini_fields().items() if v is not None}
    src = analysis.source
    if src.title:
        meta["name"] = src.title
    if src.artist:
        meta["artist"] = src.artist
    chart = Chart(
        tempo=ctx.tempo,
        tracks=[
            r.track for r in results if r.track is not None and (r.track.notes or r.track.hits)
        ],
        meta=meta,
    )
    return chart, results


# ── Published-rule check ────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RuleResult:
    rule: str
    severity: str
    part: str
    difficulty: str
    opportunities: int
    failures: int
    first_fail_s: float | None


def check_published(chart: Chart, rule_set=None) -> list[RuleResult]:
    """Every rule of `rule_set` (default: complete.yaml) with opportunities on `chart`, with its
    failing count."""
    from t2.style import mine, rules  # style pulls numpy/pandas; keep the builder import light

    rule_set = rule_set or rules.load_rules(rules.PUBLISHED_PATH.with_name("complete.yaml"))
    checks = mine.build_checks(rule_set, [])
    severity = {r["id"]: r["severity"] for r in rule_set.rules}
    out = []
    for key, (n, ok, _, first_fail) in mine.count_chart(chart, checks, None).items():
        rule, part, diff = key.split("|")
        out.append(RuleResult(rule, severity[rule], part, diff, n, n - ok, first_fail))
    return sorted(out, key=lambda r: (r.part, r.difficulty, r.rule))


def failing_by_severity(results: Iterable[RuleResult]) -> dict[str, int]:
    """Failing opportunities per severity (error / warning / info)."""
    c: Counter = Counter()
    for r in results:
        c[r.severity] += r.failures
    return {s: c.get(s, 0) for s in ("error", "warning", "info")}
