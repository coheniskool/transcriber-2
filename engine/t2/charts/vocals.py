"""Vocals builder (T17d): `analysis.json` notes, lyric syllables and phrases to a `PART VOCALS` `Track`.

Vocals have one level, so the track keeps `difficulty=None`. The policy:

1. **Timing.** Note starts and ends snap to the 1/32 note. Notes never touch: each ends at least a 1/64
   note before the next one starts (`pub.vocals.note_gap`).
2. **Pitch.** Folded by octaves into 36..83 (`pub.vocals.pitch_range`). A talky note carries the lyric
   marker `#`, which is how `.mid` says it; a `+` lyric is a slide.
3. **Lyrics.** Each syllable sits on its note's tick, text kept verbatim (CH markers included). A
   syllable with no note is dropped and counted.
4. **Phrases.** Each detected phrase runs from its first note to its last; a note outside every phrase
   joins the one before it. A phrase is at least a quarter note (`pub.vocals.phrase_min_quarter`): it is
   lengthened, or joined with the next one when there is no room. Phrases never overlap.
"""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass

from t2.charts.builder import BuildContext, BuildResult, merge_spans
from t2.schema.events import Lyric, Note, NoteFlag, Part, Span, SpanKind, Track

DETECTOR = "t17d.vocals"
LOW, HIGH = 36, 83
_TALKY_PITCH = 60
_EPS = 1e-6


def _fold(pitch: int) -> int:
    while pitch < LOW:
        pitch += 12
    while pitch > HIGH:
        pitch -= 12
    return pitch


@dataclass(slots=True)
class VocalsBuilder:
    """`PartBuilder` for lead vocals (`part="harm1"` builds a harmony line the same way)."""

    part: Part = "vocals"

    def build(self, ctx: BuildContext) -> BuildResult:
        result = BuildResult(part=self.part, track=None)
        det = ctx.analysis.parts.get(self.part)
        if det is None or det.status != "ok" or det.value is None:
            result.notes.append(f"{self.part}: no ok detector output; no track")
            return result
        log: Counter = Counter()
        res = ctx.res
        step, gap = res // 8, res // 16
        source = sorted((n for n in det.value.notes), key=lambda n: n.onset)
        lyrics = {x.time: x.text for x in det.value.lyrics}
        log["lyrics_without_note"] = len(set(lyrics) - {n.onset for n in source})

        def snap(seconds: float) -> int:
            return max(round(ctx.tick_float(seconds) / step) * step, 0)

        starts: list[int] = []
        for n in source:
            tick = snap(n.onset)
            if starts and tick < starts[-1] + 2 * gap:
                tick = starts[-1] + 2 * gap
                log["note_moved_later"] += 1
            starts.append(tick)

        track = Track(part=self.part)
        edited: list[float] = []
        ends: list[int] = []
        for i, (n, tick) in enumerate(zip(source, starts, strict=True)):
            end = max(snap(n.offset), tick + gap)
            if i + 1 < len(starts) and end > starts[i + 1] - gap:
                end = starts[i + 1] - gap
                log["note_shortened_for_gap"] += 1
            ends.append(end)
            text = lyrics.get(n.onset, "")
            talky = n.pitch is None or NoteFlag.PITCHLESS in n.flags
            if talky and not text.endswith(("#", "^")):
                text += "#"
            pitch = _TALKY_PITCH if n.pitch is None else _fold(n.pitch)
            if n.pitch is not None and pitch != n.pitch:
                log["pitch_folded"] += 1
                edited.append(ctx.seconds(tick))
            flags = tuple(
                f
                for f, on in (
                    (NoteFlag.SLIDE, text.endswith("+")),
                    (NoteFlag.PITCHLESS, text.endswith(("#", "^"))),
                )
                if on
            )
            t0, t1 = ctx.seconds(tick), ctx.seconds(end)
            track.notes.append(
                Note(
                    onset=t0,
                    offset=t1,
                    pitch=pitch,
                    confidence=n.confidence,
                    flags=flags,
                    tick=tick,
                    tick_end=end,
                )
            )
            if text:
                track.lyrics.append(Lyric(time=t0, text=text, end=t1, tick=tick))
            else:
                log["note_without_lyric"] += 1

        track.spans = self._phrases(ctx, det.value.spans, source, starts, ends, log)
        log["notes"] = len(track.notes)
        log["phrases"] = len(track.spans)
        result.track = track
        result.log = {k: v for k, v in sorted(log.items()) if v}
        result.flags = merge_spans(
            edited,
            target=f"chart.{self.part}",
            detector=DETECTOR,
            flag="chart_edit",
            message="vocal pitch folded into the charted range",
        )
        return result

    def _phrases(self, ctx, spans, source, starts, ends, log) -> list[Span]:
        heads = sorted(s.start for s in spans if s.kind == SpanKind.PHRASE)
        groups: list[list[int]] = []  # [first tick, last end tick]
        current = None
        for n, tick, end in zip(source, starts, ends, strict=True):
            phrase = bisect.bisect_right(heads, n.onset + _EPS) - 1
            if not groups or phrase != current:
                groups.append([tick, end])
                current = phrase
            else:
                groups[-1][1] = end

        out: list[list[int]] = []
        for i, (a, b) in enumerate(groups):
            if out and out[-1][1] - out[-1][0] < ctx.res:  # no room to lengthen: join
                if out[-1][0] + ctx.res > a:
                    out[-1][1] = b
                    log["phrase_joined"] += 1
                    continue
                out[-1][1] = out[-1][0] + ctx.res
                log["phrase_lengthened"] += 1
            out.append([a, b])
        if out and out[-1][1] - out[-1][0] < ctx.res:
            out[-1][1] = out[-1][0] + ctx.res
            log["phrase_lengthened"] += 1
        return [
            Span(SpanKind.PHRASE, ctx.seconds(a), ctx.seconds(b), tick=a, tick_end=b)
            for a, b in out
        ]
