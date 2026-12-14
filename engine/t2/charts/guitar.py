"""Guitar Expert builder (T17a): `analysis.json` guitar notes to a 5-fret Expert `Track`.

T17d reuses it for the other 5-lane parts: `bass_builder()` is the same policy on the bass notes;
`keys_builder()` follows the C3 keys page instead where it differs (C10: not the guitar/bass or
scan-chart lane limits): green and orange may share a 3-note chord, there is no open note (one becomes
green), and a sustained chord leaves an 1/8 note before the next onset
(`pub.keys.all.sustained_chord_gap`). Keys lanes are the detector's (STRUM's pitch ranges); only notes
with no lane use the pitch contour, so no prior is needed to fold keys and `use_priors` stays off.

Policy, in the order it runs (each step counts its changes in `BuildResult.log`):

1. **Lanes.** A note that carries a `lane` keeps it: that is STRUM's fret mapper, and with R31 dropped
   no other lane model exists. A note with only a `pitch` gets a lane from its **pitch contour**
   (`contour_lanes`): its place in the pitch range of the notes around it (±`window_s`), cut into five
   lanes, then nudged so a higher pitch moves up a lane, a lower one down and a repeated pitch stays.
   Chords take adjacent lanes from their lowest pitch. Notes with neither are dropped.
2. **Grid.** Onsets snap to the 1/16 note or the 1/8-note triplet, one grid per beat
   (`builder.snap_onsets`). Notes that land on one tick form one chord.
3. **Chord shapes** (published rules): an open note never shares a chord; at most `max_chord` gems
   (3; scan-chart's limit is 4), lowest confidence dropped first; a 3-gem chord never holds green and
   orange together (`pub.gb.expert.no_3chord_green_orange`), so orange moves to blue (or green to red).
   Every gem of a chord gets one length (`pub.gb.all.chord_same_length`).
4. **Sustains** (C03 = measured practice; C07 gaps; C08 no extended sustains): a detected length becomes
   a sustain only if, after it is cut to leave `max(1/32 note, 40 ms)` before the next onset, it is at
   least `min_sustain_beats` (3/8 beat: 98 % of Tier 1 guitar Expert charts have no shorter tail) and
   100 ms (scan-chart's baby sustain). It ends on the 1/16 grid when that still leaves the gap. C03 chose
   the measured tail length over C3's "next onset further than a dotted 8th (8th at 100 BPM or slower)",
   so that threshold is off by default (`c3_min_ioi=True` turns it on; the lint reports it). Other
   notes are written 1/64 note long, under the `.mid` sustain cutoff (`pub.gb.all.min_note_length`).
5. **HOPOs**: natural only, from the song.ini threshold (`ChartSettings`), resolved exactly as Clone
   Hero and S2's reader resolve them, so `midi_write` adds no forcing marker. No forced HOPO or strum is
   written: the detector does not say how a note was picked, and C09 keeps forcing off lower difficulties.

**Priors (S4c) and playability.** Priors never apply to STRUM-laned notes (decision S6 = a, 2026-12-14).
With `use_priors=True` and a `priors.json` mapping, the contour mapper cuts the pitch range by the
corpus lane shares (`lane_share_0..4` medians) instead of five equal parts; off by default. Playability
always wins: steps 3 and 4 run after any prior and are hard limits, never traded against a prior.

**Review flags** (`BuildResult.flags`, target `chart.guitar.expert`, detector `t17a.guitar`):
`low_confidence` (onsets in the least-confident `low_conf_share` of the song, score = lowest
confidence), `lane_from_contour` (lanes guessed from pitch), `chart_edit` (a chord was reshaped or
notes merged on the grid: the chart says something the detector did not). T18 joins these with
`analysis.review` (tempo disagreement etc.) for `review.json`.
"""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from t2.charts.builder import (
    BuildContext,
    BuildResult,
    low_confidence_spans,
    merge_spans,
    snap_onsets,
)
from t2.schema.analysis import ReviewSpan
from t2.schema.events import BLUE, GREEN, OPEN, ORANGE, RED, Note, Part, Track

FRETS = (GREEN, RED, 2, BLUE, ORANGE)


@dataclass(slots=True)
class GuitarPolicy:
    """Knobs of the guitar policy (module docstring). Defaults are the T17a decisions."""

    max_chord: int = 3
    min_sustain_beats: float = 0.375
    min_sustain_ms: float = 100.0
    gap_beats: float = 0.125  # 1/32 note after a sustain (C07)
    gap_ms: float = 40.0  # scan-chart's bad sustain gap (C07)
    short_len_beats: float = 0.0625  # written length of a non-sustained gem (1/64 note)
    c3_min_ioi: bool = False  # C03: off; on = sustain only before a gap over a dotted 8th
    window_s: float = 4.0  # pitch contour window, each side
    low_conf_share: float = 0.1
    use_priors: bool = False  # S6 = a: off; never applied to STRUM lanes
    priors: Mapping[str, Any] | None = None
    open_notes: bool = True  # keys: no open note, so one is written green
    split_green_orange: bool = True  # guitar/bass only: no 3-note chord with green and orange
    chord_gap_beats: float | None = None  # keys: longer gap after a sustained chord


# ── Pitch contour to lanes ──────────────────────────────────────────────────────


def lane_cuts(weights: Sequence[float] | None = None) -> list[float]:
    """Upper edges (0..1) of lanes 0..3 for lane shares `weights` (equal when None)."""
    w = [max(float(x), 1e-6) for x in (weights or (1.0,) * 5)]
    total, acc, cuts = sum(w), 0.0, []
    for x in w[:4]:
        acc += x / total
        cuts.append(acc)
    return cuts


def contour_lanes(
    groups: Sequence[tuple[float, Sequence[int]]],
    *,
    window_s: float = 4.0,
    weights: Sequence[float] | None = None,
) -> list[list[int]]:
    """Lanes for pitched onsets `(time, pitches)`, in time order (module docstring, step 1)."""
    cuts = lane_cuts(weights)
    times = [t for t, _ in groups]
    lows = [min(p) for _, p in groups]
    out: list[list[int]] = []
    prev: tuple[int, int] | None = None  # (lowest pitch, lane) of the previous single note
    for i, (t, pitches) in enumerate(groups):
        a, b = bisect.bisect_left(times, t - window_s), bisect.bisect_right(times, t + window_s)
        near = sorted(lows[a:b])
        lo = near[int(0.1 * (len(near) - 1))]
        hi = near[round(0.9 * (len(near) - 1))]
        p = min(pitches)
        if hi - lo >= 4:
            x = min(max((p - lo) / (hi - lo), 0.0), 1.0)
        else:  # narrow range: one lane per two semitones around the middle
            x = min(max(0.5 + (p - (lo + hi) / 2) / 10.0, 0.0), 1.0)
        lane = bisect.bisect_right(cuts, x - 1e-9) if x < 1.0 else 4
        if prev is not None and len(set(pitches)) == 1:
            pp, pl = prev
            if p == pp:
                lane = pl
            elif p > pp and lane <= pl:
                lane = min(pl + 1, 4)
            elif p < pp and lane >= pl:
                lane = max(pl - 1, 0)
        size = min(len(set(pitches)), 3)
        lane = min(lane, 5 - size)
        out.append(list(range(lane, lane + size)))
        prev = (p, lane) if size == 1 else None
    return out


def prior_lane_weights(priors: Mapping[str, Any], part: str = "guitar") -> list[float] | None:
    """Median lane shares of `part` Expert from a `priors.json` mapping (pooled), or None."""
    try:
        feats = priors["parts"][part]["expert"]["pooled"]["features"]
        p50 = 4  # position of p50 in `priors.STATS`
        return [float(feats[f"lane_share_{k}"][p50]) for k in range(5)]
    except (KeyError, TypeError, IndexError):
        return None


# ── HOPO resolution ─────────────────────────────────────────────────────────────


def natural_kinds(onsets: Sequence[tuple[int, frozenset[int]]], threshold: int) -> list[str]:
    """Strum or HOPO per onset with no forcing: Clone Hero's natural-HOPO rule as `midi_notes` reads
    it (a single note within `threshold` ticks of the previous onset, not the same single note and not
    a note of the previous chord)."""
    out, prev = [], None
    for tick, lanes in onsets:
        natural = False
        if prev is not None and tick - prev[0] <= threshold and len(lanes) == 1:
            same = len(prev[1]) == 1 and lanes == prev[1]
            in_chord = len(prev[1]) > 1 and lanes <= prev[1]
            natural = not (same or in_chord)
        out.append("hopo" if natural else "strum")
        prev = (tick, lanes)
    return out


# ── The builder ─────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class _Onset:
    tick: int
    gems: dict[int, Note]  # lane -> best-confidence source note
    end_s: float  # latest detected offset
    merged: int = 0  # source onsets merged into this tick beyond the first
    contour: bool = False


@dataclass(slots=True)
class GuitarBuilder:
    """`PartBuilder` for 5-fret Expert: guitar, and bass and keys through the two functions below."""

    part: Part = "guitar"
    policy: GuitarPolicy = field(default_factory=GuitarPolicy)

    def build(self, ctx: BuildContext) -> BuildResult:
        res, pol, log = ctx.res, self.policy, Counter()
        result = BuildResult(part=self.part, track=None)
        det = ctx.analysis.parts.get(self.part)
        if det is None or det.status != "ok" or det.value is None:
            result.notes.append(f"{self.part}: no ok detector output; no track")
            return result
        target = f"chart.{self.part}.expert"

        # 1. lanes
        laned = [n for n in det.value.notes if n.lane is not None]
        pitched = [n for n in det.value.notes if n.lane is None and n.pitch is not None]
        log["dropped_no_lane_or_pitch"] = len(det.value.notes) - len(laned) - len(pitched)
        weights = None
        if pol.use_priors:
            if pitched and pol.priors is not None:
                weights = prior_lane_weights(pol.priors, self.part)
            result.notes.append(
                "priors: lane shares used for pitch-contour lanes only; STRUM lanes left as detected"
                if weights
                else "priors: requested but not applied (no pitch-only notes or no lane shares)"
            )
        sources: list[tuple[Note, int, bool]] = [(n, n.lane, False) for n in laned]
        if pitched:
            by_onset: dict[float, list[Note]] = {}
            for n in pitched:
                by_onset.setdefault(n.onset, []).append(n)
            keys = sorted(by_onset)
            lanes = contour_lanes(
                [(t, [n.pitch for n in by_onset[t]]) for t in keys],
                window_s=pol.window_s,
                weights=weights,
            )
            for t, ls in zip(keys, lanes, strict=True):
                ranks = sorted({n.pitch for n in by_onset[t]})
                # chord: lowest distinct pitches take the lanes, the rest share the top lane (deduped)
                for n in by_onset[t]:
                    sources.append((n, ls[min(ranks.index(n.pitch), len(ls) - 1)], True))
            log["lanes_from_contour"] = len(pitched)

        # 2. grid
        sources.sort(key=lambda s: (s[0].onset, s[1]))
        ticks = snap_onsets([ctx.tick_float(n.onset) for n, _, _ in sources], res)
        onsets: dict[int, _Onset] = {}
        firsts: dict[int, float] = {}
        for (n, lane, contour), tick in zip(sources, ticks, strict=True):
            o = onsets.setdefault(tick, _Onset(tick, {}, n.offset))
            if n.onset != firsts.setdefault(tick, n.onset):
                o.merged += 1
            o.end_s = max(o.end_s, n.offset)
            o.contour |= contour
            best = o.gems.get(lane)
            if best is None or (n.confidence or 0.0) > (best.confidence or 0.0):
                o.gems[lane] = n
        order = [onsets[t] for t in sorted(onsets)]
        log["snap_merged_onsets"] = sum(1 for o in order if o.merged)

        # 3. chord shapes
        edited: list[float] = []
        for o in order:
            before = set(o.gems)
            if OPEN in o.gems and not pol.open_notes:
                o.gems.setdefault(GREEN, o.gems.pop(OPEN))
                log["open_written_green"] += 1
            if OPEN in o.gems and len(o.gems) > 1:
                del o.gems[OPEN]
                log["open_removed_from_chord"] += 1
            while len(o.gems) > pol.max_chord:
                worst = min(o.gems, key=lambda ln: (o.gems[ln].confidence or 0.0, -ln))
                del o.gems[worst]
                log["chord_gem_dropped"] += 1
            if pol.split_green_orange and len(o.gems) >= 3 and {GREEN, ORANGE} <= set(o.gems):
                if BLUE not in o.gems:
                    o.gems[BLUE] = o.gems.pop(ORANGE)
                elif RED not in o.gems:
                    o.gems[RED] = o.gems.pop(GREEN)
                else:
                    del o.gems[ORANGE]
                log["chord_green_orange_reshaped"] += 1
            if set(o.gems) != before or o.merged:
                edited.append(ctx.seconds(o.tick))

        # 4. sustains
        short = max(round(pol.short_len_beats * res), 1)
        min_sus = max(round(pol.min_sustain_beats * res), ctx.settings.sustain_cutoff + 1)
        bpm = ctx.song_bpm()
        min_ioi = (0.75 if bpm > 100 else 0.5) * res if pol.c3_min_ioi else 0
        ends: list[int] = []
        for i, o in enumerate(order):
            nxt = order[i + 1].tick if i + 1 < len(order) else None
            want = round(ctx.tick_float(o.end_s))
            if nxt is not None and nxt - o.tick <= min_ioi:
                if want - o.tick > ctx.settings.sustain_cutoff:
                    log["sustain_dropped_c3_ioi"] += 1
                want = min(want, o.tick)  # no room for a sustain under C3's threshold
            limit = None
            if nxt is not None:
                beats = pol.gap_beats
                if pol.chord_gap_beats is not None and len(o.gems) > 1:
                    beats = max(beats, pol.chord_gap_beats)
                gap = max(round(beats * res), ctx.ticks_before(nxt, pol.gap_ms))
                limit = nxt - gap
            end = want if limit is None else min(want, limit)
            grid = (end // (res // 4)) * (res // 4)  # back to the 1/16 grid when that keeps it long
            if grid - o.tick >= min_sus:
                end = grid
            ms = (ctx.seconds(end) - ctx.seconds(o.tick)) * 1000.0
            if end - o.tick >= min_sus and ms >= pol.min_sustain_ms:
                ends.append(end)
                log["sustains"] += 1
                if end < want:
                    log["sustain_shortened"] += 1
            else:
                if want - o.tick > ctx.settings.sustain_cutoff:
                    log["sustain_dropped"] += 1
                cap = short if nxt is None else min(short, max(nxt - o.tick - 1, 1))
                ends.append(o.tick + cap)

        # 5. HOPOs and the track
        kinds = natural_kinds(
            [(o.tick, frozenset(o.gems)) for o in order], ctx.settings.hopo_threshold
        )
        log["natural_hopos"] = kinds.count("hopo")
        track = Track(
            part=self.part,
            difficulty="expert",
            settings={
                "hopo_threshold_ticks": ctx.settings.hopo_threshold,
                "sustain_cutoff_ticks": ctx.settings.sustain_cutoff,
            },
        )
        for o, end, kind in zip(order, ends, kinds, strict=True):
            t0, t1 = ctx.seconds(o.tick), ctx.seconds(end)
            for lane in sorted(o.gems):
                src = o.gems[lane]
                track.notes.append(
                    Note(
                        onset=t0,
                        offset=t1,
                        lane=lane,
                        confidence=src.confidence,
                        kind=kind,
                        tick=o.tick,
                        tick_end=end,
                    )
                )
        log["onsets"] = len(order)
        log["gems"] = len(track.notes)
        result.track = track
        result.log = {k: v for k, v in sorted(log.items()) if v}
        result.flags = self._flags(order, edited, target, ctx)
        return result

    def _flags(
        self, order: list[_Onset], edited: list[float], target: str, ctx: BuildContext
    ) -> list[ReviewSpan]:
        pol, detector = self.policy, f"t17a.{self.part}"
        conf = {
            ctx.seconds(o.tick): min(
                (n.confidence for n in o.gems.values() if n.confidence is not None), default=None
            )
            for o in order
        }
        flags = low_confidence_spans(conf, pol.low_conf_share, target=target, detector=detector)
        flags += merge_spans(
            (ctx.seconds(o.tick) for o in order if o.contour),
            target=target,
            detector=detector,
            flag="lane_from_contour",
            message="lanes guessed from the pitch contour (no fret mapper output)",
        )
        flags += merge_spans(
            edited,
            target=target,
            detector=detector,
            flag="chart_edit",
            message="chord reshaped or onsets merged on the grid by the chart policy",
        )
        return sorted(flags, key=lambda f: (f.start, f.flags))


def bass_builder(policy: GuitarPolicy | None = None) -> GuitarBuilder:
    """Bass Expert: the guitar policy on the bass notes (C3 treats the two alike)."""
    return GuitarBuilder(part="bass", policy=policy or GuitarPolicy())


def keys_builder(policy: GuitarPolicy | None = None) -> GuitarBuilder:
    """5-lane keys Expert under the C3 keys rules (module docstring)."""
    policy = policy or GuitarPolicy(open_notes=False, split_green_orange=False, chord_gap_beats=0.5)
    return GuitarBuilder(part="keys", policy=policy)
