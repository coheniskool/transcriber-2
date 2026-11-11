"""T10c: generic onset F1, offset search and the drum scorer, on synthetic data only."""

from __future__ import annotations

import json
import random
from pathlib import Path

import mido
import pytest

from t2.bench import drum_score as ds
from t2.bench.onset_f1 import match_times, onset_f1, score_onsets, search_offset
from t2.cli import main
from t2.schema.events import DrumHit


def _pattern(n: int = 120, seed: int = 3) -> list[tuple[float, int]]:
    """Irregular multi-lane onsets, 2-8 per second, so the shuffle floor is meaningful."""
    rng = random.Random(seed)
    out, t = [], 1.0
    for _ in range(n):
        t += rng.choice([0.125, 0.25, 0.25, 0.375, 0.5])
        out.append((round(t, 4), rng.choice([0, 1, 2, 3, 4])))
    return out


# ── generic module ──────────────────────────────────────────────────────────────


def test_self_score_is_perfect_per_label_and_micro():
    ref = _pattern()
    res = onset_f1(ref, ref)
    assert res.micro.f1 == 1.0 and res.micro.precision == 1.0 and res.micro.recall == 1.0
    assert all(s.f1 == 1.0 for s in res.per_label.values())
    assert sum(s.n_ref for s in res.per_label.values()) == len(ref)


def test_tolerance_boundary_and_one_to_one():
    assert match_times([1.0], [1.1], 0.1)[0] == 1  # exactly at tolerance counts
    assert match_times([1.0], [1.11], 0.1)[0] == 0
    res = onset_f1([(1.0, "a")], [(0.98, "a"), (1.02, "a")])
    assert (res.micro.tp, res.micro.fp, res.micro.fn) == (1, 1, 0)
    assert res.micro.precision == 0.5 and res.micro.recall == 1.0


def test_labels_must_agree():
    res = onset_f1([(1.0, 0), (2.0, 1)], [(1.0, 1), (2.0, 0)])
    assert res.micro.tp == 0 and res.micro.f1 == 0.0
    res2 = onset_f1([(1.0, 0)], [(1.0, 0), (5.0, 3)])
    assert res2.per_label[3].fp == 1 and res2.per_label[3].f1 == 0.0
    assert res2.micro.tp == 1 and res2.micro.fp == 1


def test_empty_inputs_do_not_divide_by_zero():
    assert onset_f1([], []).micro.f1 == 0.0
    assert onset_f1([(1.0, 0)], []).micro.recall == 0.0
    assert onset_f1([], [(1.0, 0)]).micro.precision == 0.0


@pytest.mark.parametrize("shift", [0.04, -0.07, 0.13])
def test_offset_search_recovers_known_shift(shift):
    ref = _pattern()
    pred = [(t + shift, lane) for t, lane in ref]
    res = search_offset(ref, pred)
    assert res.micro.f1 == 1.0
    assert abs(res.best_offset_s + shift) <= 0.010 + 1e-9  # the correction to add to pred
    assert res.searched


def test_offset_search_ties_prefer_exact_shift_on_sparse_data():
    ref = [(t * 1.0, 0) for t in range(1, 12)]  # 1 Hz: a plateau of offsets all score 100%
    pred = [(t + 0.04, 0) for t, _ in ref]
    res = search_offset(ref, pred)
    assert res.best_offset_s == pytest.approx(-0.04, abs=1e-9)


def test_offset_range_and_step_are_configurable():
    ref = _pattern()
    pred = [(t + 0.45, lane) for t, lane in ref]
    assert search_offset(ref, pred, max_offset_s=0.2).micro.f1 < 1.0  # shift outside the range
    res = search_offset(ref, pred, max_offset_s=0.5, step_s=0.05)
    assert res.micro.f1 == 1.0 and res.best_offset_s == pytest.approx(-0.45)
    assert score_onsets(ref, ref, search=False).best_offset_s == 0.0
    with pytest.raises(ValueError):
        search_offset(ref, ref, step_s=0)


# ── drum scorer on synthetic hit lists ──────────────────────────────────────────


def _hits() -> list[DrumHit]:
    return [DrumHit(t, lane, cymbal=True if lane >= 2 else None) for t, lane in _pattern()]


def test_drum_controls_synthetic():
    ref = _hits()
    c = ds.controls(ref, shift_s=0.040)
    assert c["self"].f1 == 1.0 and c["self"].best_offset_s == 0.0
    assert c["shifted"].f1 == 1.0
    assert abs(c["shifted"].best_offset_s + 0.040) <= 0.010 + 1e-9
    # random times at 2-8 hits/s with +-100 ms windows sit near chance, far below 1.0
    assert c["shuffled"].f1 < 0.45


def test_shuffled_is_seeded_and_keeps_lane_counts():
    ref = _hits()
    a, b = ds.shuffled(ref, seed=1), ds.shuffled(ref, seed=1)
    assert [h.time for h in a] == [h.time for h in b]
    assert [h.lane for h in a] == [h.lane for h in ref]
    assert [h.time for h in a] != [h.time for h in ds.shuffled(ref, seed=2)]


def test_split_cymbal_label():
    ref = [DrumHit(1.0, 2, cymbal=True), DrumHit(2.0, 2, cymbal=False)]
    pred = [DrumHit(1.0, 2, cymbal=False), DrumHit(2.0, 2, cymbal=False)]
    assert ds.score_drums(pred, ref, search=False).f1 == 1.0
    split = ds.score_drums(pred, ref, search=False, split_cymbal=True)
    assert split.micro.tp == 1 and split.per_label["2c"].f1 == 0.0
    unknown = ds.score_drums([DrumHit(1.0, 2)], ref, search=False, split_cymbal=True)
    assert unknown.micro.tp == 0  # cymbal=None is "2?" and matches nothing


# ── chart reading ───────────────────────────────────────────────────────────────


def _write_mid(path: Path, notes: list[tuple[int, int]], toms=(), ppq=480, bpm=120) -> None:
    """Tempo track plus PART DRUMS with (tick, note) gems and (start, end, marker) tom spans."""
    mf = mido.MidiFile(ticks_per_beat=ppq)
    mf.tracks.append(
        mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0)])
    )
    events = [(t, "on", n) for t, n in notes] + [(t + 10, "off", n) for t, n in notes]
    for a, b, m in toms:
        events += [(a, "on", m), (b, "off", m)]
    events.sort(key=lambda e: (e[0], e[1] == "on"))
    tr = mido.MidiTrack([mido.MetaMessage("track_name", name="PART DRUMS", time=0)])
    last = 0
    for t, kind, n in events:
        tr.append(
            mido.Message(
                "note_on" if kind == "on" else "note_off", note=n, velocity=100, time=t - last
            )
        )
        last = t
    mf.tracks.append(tr)
    mf.save(path)


def test_read_mid_lanes_times_cymbals_and_double_kick(tmp_path):
    # 480 tpq at 120 bpm: one beat (480 ticks) = 0.5 s
    notes = [
        (0, 96),
        (480, 97),
        (960, 98),
        (960, 98),
        (1440, 99),
        (1920, 100),
        (2400, 95),
        (3000, 95),
    ]
    _write_mid(tmp_path / "notes.mid", notes, toms=[(1440, 1450, 111)])
    ref = ds.read_chart_drums(tmp_path)
    assert [(round(h.time, 3), h.lane) for h in ref.hits] == [
        (0.0, 0), (0.5, 1), (1.0, 2), (1.5, 3), (2.0, 4)
    ]  # fmt: skip
    by_lane = {h.lane: h.cymbal for h in ref.hits}
    assert by_lane[2] is True and by_lane[3] is False and by_lane[4] is True  # blue marked a tom
    assert ref.dropped_double_kick == 2 and ref.fmt == "mid" and not ref.five_lane
    with_dk = ds.read_chart_drums(tmp_path, include_double_kick=True)
    assert sum(1 for h in with_dk.hits if h.lane == 0) == 3


def test_read_chart_text_with_tempo_change_and_cymbal_markers(tmp_path):
    text = "\n".join(  # noqa: FLY002
        [
            "[Song]", "{", "  Resolution = 192", "}",
            "[SyncTrack]", "{", "  0 = B 120000", "  384 = B 60000", "}",
            "[ExpertDrums]", "{",
            "  0 = N 0 0", "  192 = N 1 0", "  192 = N 66 0", "  192 = N 2 0",
            "  384 = N 3 0", "  576 = N 4 0", "  576 = N 32 0", "}",
            "[HardDrums]", "{", "  0 = N 1 0", "}",
        ]
    )  # fmt: skip
    (tmp_path / "notes.chart").write_text(text, encoding="utf-8")
    ref = ds.read_chart_drums(tmp_path)
    # 120 bpm: 192 ticks = 0.5 s; from tick 384 (1.0 s) 60 bpm: 192 ticks = 1.0 s
    assert [(round(h.time, 3), h.lane) for h in ref.hits] == [
        (0.0, 0), (0.5, 1), (0.5, 2), (1.0, 3), (2.0, 4)
    ]  # fmt: skip
    cym = {h.lane: h.cymbal for h in ref.hits}
    assert (
        cym[2] is True and cym[3] is False and cym[4] is False
    )  # markers exist; only yellow has one
    assert ref.dropped_double_kick == 1 and ref.fmt == "chart"


def test_score_against_chart_folder_and_missing_chart(tmp_path):
    notes = [(240 * i, 96 + (i % 5)) for i in range(80)]
    _write_mid(tmp_path / "notes.mid", notes)
    ref = ds.read_chart_drums(tmp_path)
    assert len(ref.hits) == 80
    res, _ = ds.score_drums_vs_chart(ds.shifted(ref.hits, 0.04), tmp_path)
    assert res.micro.f1 == 1.0 and abs(res.best_offset_s + 0.04) <= 0.01 + 1e-9
    with pytest.raises(FileNotFoundError):
        ds.read_chart_drums(tmp_path / "nothing")


def test_hits_from_analysis_and_cli(tmp_path, capsys):
    from t2.schema import io
    from t2.schema.analysis import (
        AnalysisFile,
        Detected,
        Provenance,
        RunInfo,
        SongAnalysis,
        Source,
    )
    from t2.schema.events import Track

    notes = [(240 * i, 96 + (i % 5)) for i in range(80)]
    _write_mid(tmp_path / "notes.mid", notes)
    ref = ds.read_chart_drums(tmp_path)
    by = Provenance("strum.drums")
    pending = lambda: Detected(by=Provenance("x"))
    af = AnalysisFile(
        source=Source("file", "x.wav", "0" * 64, 40.0, 44100, 2),
        song=SongAnalysis(pending(), pending(), pending(), pending(), pending(), pending()),
        run=RunInfo("test", "2026-11-11T00:00:00+00:00", "cpu", 1.0),
        parts={
            "drums": Detected(
                by=by, status="ok", value=Track(part="drums", hits=ds.shifted(ref.hits, 0.04))
            )
        },
    )
    p = tmp_path / "analysis.json"
    io.dump(af, p)
    assert len(ds.hits_from_analysis(p)) == len(ref.hits)
    out = tmp_path / "score.json"
    assert (
        main(["bench", "drums", "--pred", str(p), "--chart", str(tmp_path), "--out", str(out)]) == 0
    )
    data = json.loads(out.read_text())
    assert data["micro"]["f1"] == 1.0 and data["best_offset_s"] == pytest.approx(-0.04)
    assert "micro" in capsys.readouterr().out
