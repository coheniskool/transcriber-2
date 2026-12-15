"""T17f gameplay stage: sections, star power, drum fills, `[end]` and the CHOpt hook."""

from __future__ import annotations

import os
import statistics
from itertools import pairwise
from types import SimpleNamespace

import pytest

from t2.charts.gameplay import GameplaySettings, add_gameplay, run_chopt
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.schema.events import (
    Chart,
    DrumHit,
    Note,
    Section,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    TimeSignature,
    Track,
)
from t2.style import priors

BEAT = 480
BAR = 4 * BEAT
BARS = 128
TEMPO = TempoMap(
    tempos=[TempoChange(time=0.0, bpm=120.0, tick=0)],
    time_signatures=[TimeSignature(time=0.0, numerator=4, denominator=4, tick=0)],
    resolution=BEAT,
)


def _stats(p10: float, p50: float, p90: float) -> list[float]:
    return [100, p50, p10, p10, p50, p90, p90]


def _entry(**features) -> dict:
    block = {"n_songs": 100, "features": {k: _stats(*v) for k, v in features.items()}}
    return {"pooled": block, "slices": {}}


SP = {"sp_per_min": (1.7, 2.6, 3.6), "sp_len_beats": (3.25, 4, 4.5), "sp_gap_beats": (26, 32, 42)}
PRIOR = {
    "guitar": _entry(**SP),
    "vocals": _entry(**{**SP, "sp_len_beats": (4.5, 8, 12)}),
    "drums": _entry(
        **SP,
        fill_per_min=(4, 6.4, 8.8),
        fill_spacing_beats=(8, 16, 16),
        fill_after_sp_beats=(13.75, 16, 20),
    ),
    "song": _entry(section_min_beats=(12.5, 16, 32)),
}


def _t(tick: int) -> float:
    return TEMPO.seconds_at(tick)


def _note(tick: int, sustain: int = 0) -> Note:
    return Note(
        onset=_t(tick), offset=_t(tick + sustain), lane=0, tick=tick, tick_end=tick + sustain
    )


def _chart() -> Chart:
    beats = range(0, BARS * BAR, BEAT)
    # every fourth bar ends on a held note
    guitar = [_note(t, 400 if t % (4 * BAR) == 3 * BEAT else 0) for t in beats]
    drums = [DrumHit(time=_t(t), lane=0, tick=t) for t in beats]
    phrases = [
        Span(SpanKind.PHRASE, _t(i * BAR), _t((i + 2) * BAR), tick=i * BAR, tick_end=(i + 2) * BAR)
        for i in range(0, BARS - 2, 4)
    ]
    sung = [_note(p.tick, BEAT) for p in phrases]
    return Chart(
        tempo=TEMPO,
        tracks=[
            Track(part="guitar", difficulty="expert", notes=guitar),
            Track(part="drums", difficulty="expert", hits=drums),
            Track(part="vocals", notes=sung, spans=phrases),
        ],
    )


def _analysis(sections: list[tuple[float, str]]):
    value = [Section(start=s, name=n) for s, n in sections]
    return SimpleNamespace(
        source=SimpleNamespace(duration=_t(BARS * BAR)),
        song=SimpleNamespace(sections=SimpleNamespace(status="ok", value=value)),
    )


SECTIONS = [(0.1, "Intro"), (16.1, "Verse 1"), (18.0, "Blip"), (48.0, "[Chorus]")]


def _spans(chart: Chart, part: str, kind: SpanKind) -> list[tuple[int, int]]:
    return [(s.tick, s.tick_end) for t in chart.tracks if t.part == part for s in t.spans
            if s.kind == kind]  # fmt: skip


@pytest.fixture(scope="module")
def built():
    return add_gameplay(_chart(), _analysis(SECTIONS), PRIOR)


def test_sections_are_on_bar_lines_and_short_ones_merge(built):
    chart, report = built
    assert [(s.tick % BAR, s.name) for s in chart.sections] == [
        (0, "Intro"),
        (0, "Verse 1"),
        (0, "Chorus"),
    ]
    assert report.sections_merged == 1
    assert [e.text for e in chart.events] == ["[end]"]


def test_star_power_on_every_part_meets_the_prior(built):
    chart, _ = built
    for part in ("guitar", "drums", "vocals"):
        sp = _spans(chart, part, SpanKind.STAR_POWER)
        assert 1.7 <= len(sp) / (BARS * 2 / 60) <= 3.6, part
        assert all(a[1] < b[0] for a, b in pairwise(sp)), part
    for part in ("guitar", "drums"):
        sp = _spans(chart, part, SpanKind.STAR_POWER)
        assert all(a % BAR == 0 and b % BAR == 0 for a, b in sp)
        assert 26 <= statistics.median((b[0] - a[1]) / BEAT for a, b in pairwise(sp)) <= 42
        assert sp[-1][1] <= (BARS - 8) * BAR
    assert set(_spans(chart, "vocals", SpanKind.STAR_POWER)) <= set(
        _spans(chart, "vocals", SpanKind.PHRASE)
    )


def test_guitar_star_power_prefers_sustain_endings(built):
    chart, _ = built
    held = {n.tick for n in chart.tracks[0].notes if n.tick_end > n.tick}
    sp = _spans(chart, "guitar", SpanKind.STAR_POWER)
    on_sustain = sum((end - BEAT) in held for _, end in sp)
    assert on_sustain / len(sp) > 0.5


def test_fills_never_touch_star_power_and_follow_half_meter(built):
    chart, _ = built
    sp = _spans(chart, "drums", SpanKind.STAR_POWER)
    fills = _spans(chart, "drums", SpanKind.FILL)
    hits = {h.tick for h in chart.tracks[1].hits}
    assert fills
    for start, end in fills:
        assert end - start == BAR and start % BAR == 0 and end in hits
        assert start > sp[1][1]
        assert all(b < start or a > end for a, b in sp), (start, end)
    assert statistics.median((b[0] - a[0]) / BEAT for a, b in pairwise(fills)) == 16


def test_no_fill_over_a_roll(built):
    base = _chart()
    roll = (60 * BAR, 90 * BAR)
    base.tracks[1].spans.append(
        Span(SpanKind.ROLL, _t(roll[0]), _t(roll[1]), tick=roll[0], tick_end=roll[1])
    )
    chart, _ = add_gameplay(base, _analysis(SECTIONS), PRIOR)
    assert all(b < roll[0] or a > roll[1] for a, b in _spans(chart, "drums", SpanKind.FILL))


def test_old_placement_is_replaced_and_notes_are_untouched():
    base = _chart()
    base.tracks[1].spans.append(Span(SpanKind.FILL, _t(BEAT), _t(BAR), tick=BEAT, tick_end=BAR))
    chart, _ = add_gameplay(base, _analysis(SECTIONS), PRIOR)
    assert (BEAT, BAR) not in _spans(chart, "drums", SpanKind.FILL)
    for before, after in zip(base.tracks, chart.tracks, strict=True):
        assert before.notes == after.notes and before.hits == after.hits
    assert not _spans(chart, "drums", SpanKind.BIG_ROCK_ENDING)


def test_big_rock_ending_only_when_set():
    chart, _ = add_gameplay(
        _chart(), _analysis(SECTIONS), PRIOR, GameplaySettings(big_rock_ending=True)
    )
    bre = _spans(chart, "drums", SpanKind.BIG_ROCK_ENDING)
    assert len(bre) == 1
    assert all(end < bre[0][0] for _, end in _spans(chart, "drums", SpanKind.FILL))
    assert [e.text for e in chart.events] == ["[coda]", "[end]"]


def test_midi_round_trip_keeps_the_structure(built, tmp_path):
    chart, _ = built
    write_midi_chart(chart, tmp_path / "notes.mid")
    got = read_midi_chart(tmp_path / "notes.mid", {})
    assert [s.name for s in got.sections] == [s.name for s in chart.sections]
    for part in ("guitar", "drums", "vocals"):
        for kind in (SpanKind.STAR_POWER, SpanKind.FILL):
            assert _spans(got, part, kind) == _spans(chart, part, kind)


def test_the_prior_must_carry_the_needed_feature():
    broken = {**PRIOR, "guitar": _entry(sp_per_min=(1, 2, 3))}
    with pytest.raises(ValueError, match="guitar.sp_len_beats"):
        add_gameplay(_chart(), _analysis(SECTIONS), broken)
    assert priors.STATS.index("p10") == 2  # `_stats` above follows this order


def test_chopt_hook(tmp_path):
    none = run_chopt(tmp_path / "notes.mid", ["guitar", "vocals"], None)
    assert all(v.startswith("not checked") for v in none.values())
    missing = run_chopt(tmp_path / "notes.mid", ["guitar", "vocals"], tmp_path / "CHOpt.exe")
    assert missing["guitar"].startswith("failed") and missing["vocals"].startswith("not checked")


def test_chopt_output_that_does_not_decode_is_a_failure_not_a_crash(tmp_path):
    data = tmp_path / "bytes.bin"
    data.write_bytes(b"\x81\x8d\x90\xff")
    if os.name == "nt":
        exe = tmp_path / "chopt.cmd"
        exe.write_text(f'@echo off\ntype "{data}"\nexit /b 1\n')
    else:
        exe = tmp_path / "chopt.sh"
        exe.write_text(f'#!/bin/sh\ncat "{data}"\nexit 1\n')
        exe.chmod(0o755)
    assert run_chopt(tmp_path / "notes.mid", ["guitar"], exe)["guitar"].startswith("failed: ")
