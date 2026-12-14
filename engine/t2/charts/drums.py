"""Drums Expert builder (T17d): `analysis.json` drum hits to a 4-lane pro drums `Track`.

Lanes and the cymbal/tom choice are STRUM's, unchanged. The policy:

1. **Grid.** The 1/16 note or 1/8 triplet, one grid per beat (`builder.snap_onsets`). A beat where that
   would fold two hits of one lane into one is snapped to the 1/32 note instead.
2. **Pro markers.** Yellow, blue and green hits are cymbals or toms as detected (`midi_write` adds the
   tom markers; song.ini needs `pro_drums`). Kick and snare are never cymbals.
3. **Two hands.** At most two non-kick gems per tick (`pub.drums.all.max_two_hands`, an error): the
   least confident go first. With the kick that is at most three gems, so no five-note chord.
4. **Kicks** are written as detected. STRUM marks no 2x (Expert+) kick and none is invented here; a
   detected `DOUBLE_KICK` flag is kept.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from t2.charts.builder import (
    BuildContext,
    BuildResult,
    low_confidence_spans,
    merge_spans,
    snap_onsets,
)
from t2.schema.events import KICK, DrumHit, NoteFlag, Part, Track

DETECTOR = "t17d.drums"
_PADS_WITH_CYMBAL = (2, 3, 4)


def _snap(raw: list[float], lanes: list[int], res: int) -> list[int]:
    ticks = snap_onsets(raw, res)
    seen: set[tuple[int, int]] = set()
    fine: set[int] = set()  # beats where two hits of one lane would merge
    for r, lane, tick in zip(raw, lanes, ticks, strict=True):
        if (tick, lane) in seen:
            fine.add(math.floor(r / res))
        seen.add((tick, lane))
    step = res // 8
    return [
        max(round(r / step) * step, 0) if math.floor(r / res) in fine else t
        for r, t in zip(raw, ticks, strict=True)
    ]


@dataclass(slots=True)
class DrumsBuilder:
    """`PartBuilder` for pro drums Expert (module docstring)."""

    part: Part = "drums"
    max_hands: int = 2
    low_conf_share: float = 0.1

    def build(self, ctx: BuildContext) -> BuildResult:
        result = BuildResult(part=self.part, track=None)
        det = ctx.analysis.parts.get(self.part)
        if det is None or det.status != "ok" or det.value is None:
            result.notes.append(f"{self.part}: no ok detector output; no track")
            return result
        log: Counter = Counter()
        hits = sorted(det.value.hits, key=lambda h: (h.time, h.lane))
        ticks = _snap([ctx.tick_float(h.time) for h in hits], [h.lane for h in hits], ctx.res)

        by_tick: dict[int, dict[int, DrumHit]] = {}
        edited: set[int] = set()
        for h, tick in zip(hits, ticks, strict=True):
            gems = by_tick.setdefault(tick, {})
            best = gems.get(h.lane)
            if best is not None:
                log["snap_merged_hits"] += 1
                edited.add(tick)
            if best is None or (h.confidence or 0.0) > (best.confidence or 0.0):
                gems[h.lane] = h

        track = Track(
            part=self.part,
            difficulty="expert",
            settings={"drum_type": "four_lane_pro", "pro_drums": True},
        )
        conf: dict[float, float | None] = {}
        for tick in sorted(by_tick):
            gems = by_tick[tick]
            hands = sorted(
                (ln for ln in gems if ln != KICK),
                key=lambda ln: (-(gems[ln].confidence or 0.0), ln),
            )
            for lane in hands[self.max_hands :]:
                del gems[lane]
                log["hand_gem_dropped"] += 1
                edited.add(tick)
            t = ctx.seconds(tick)
            conf[t] = min(
                (h.confidence for h in gems.values() if h.confidence is not None), default=None
            )
            for lane in sorted(gems):
                src = gems[lane]
                cymbal = lane in _PADS_WITH_CYMBAL and bool(src.cymbal)
                flags = tuple(f for f in src.flags if f != NoteFlag.TOM_MARKER)
                if lane in _PADS_WITH_CYMBAL and not cymbal:
                    flags += (NoteFlag.TOM_MARKER,)
                    log["toms"] += 1
                log["cymbals"] += cymbal
                track.hits.append(
                    DrumHit(
                        time=t,
                        lane=lane,
                        velocity=src.velocity,
                        confidence=src.confidence,
                        cymbal=cymbal,
                        flags=flags,
                        tick=tick,
                    )
                )
        log["onsets"] = len(by_tick)
        log["gems"] = len(track.hits)
        result.track = track
        result.log = {k: v for k, v in sorted(log.items()) if v}
        target = f"chart.{self.part}.expert"
        result.flags = sorted(
            low_confidence_spans(conf, self.low_conf_share, target=target, detector=DETECTOR)
            + merge_spans(
                (ctx.seconds(t) for t in edited),
                target=target,
                detector=DETECTOR,
                flag="chart_edit",
                message="drum hits merged on the grid or a third hand gem dropped",
            ),
            key=lambda f: (f.start, f.flags),
        )
        return result
