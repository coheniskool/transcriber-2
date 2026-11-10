"""Unit tests for `t2 bench piano-stem`: note metrics, known answers, lag search, pro keys parsing,
song ordering and aggregation. No GPU, no model: transcriptions are fake note lists.
"""

from pathlib import Path

import mido
import pytest

from t2.bench import piano_stem as ps
from t2.data.chartio import pro_keys_notes

N = ps.Note


def _grid(n=30, step=0.5, base=60):
    return [N(base + (i % 7), step * i, step * i + 0.3) for i in range(n)]


def test_metric_known_answers():
    ref = _grid()
    assert ps.note_scores(ref, ref)["onset_f1"] == 1.0
    assert ps.note_scores(ref, ref)["full_f1"] == 1.0
    assert ps.note_scores(ref, [])["onset_f1"] == 0.0
    assert ps.note_scores(ref, ps.shift(ref, 0.03))["onset_f1"] == 1.0
    assert ps.note_scores(ref, ps.shift(ref, 0.07))["onset_f1"] == 0.0
    half = ps.note_scores(ref, ref[::2])
    assert half["onset_p"] == 1.0 and half["onset_r"] == pytest.approx(0.5)


def test_second_implementation_agrees_with_v1_metric():
    ref = _grid(60)
    est = ps.shift(ref[::3], 0.02) + [N(n.pitch + 1, n.start, n.end) for n in ref[1::4]]
    est += ps.shift(ref[2::5], 0.049)
    assert ps.onset_f1_independent(ref, est) == pytest.approx(
        ps.note_scores(ref, est)["onset_f1"], abs=1e-4
    )


def test_pitch_class_folding_merges_octaves():
    ref = [N(60, 0.0, 0.5), N(64, 1.0, 1.5)]
    est = [N(48, 0.0, 0.5), N(72, 0.01, 0.4), N(76, 1.0, 1.5)]  # octave doubling of C
    folded = ps.fold_pitch_class(est)
    assert [n.pitch for n in folded] == [60, 64]
    assert ps.note_scores(ref, est)["onset_f1"] == 0.0
    assert ps.note_scores(ps.fold_pitch_class(ref), folded)["onset_f1"] == 1.0


@pytest.mark.parametrize("true_lag", [-0.31, 0.0, 0.137, 0.42])
def test_lag_search_recovers_shift(true_lag):
    ref = _grid(80, step=0.37)
    lag, f1 = ps.best_lag(ref, ps.shift(ref, -true_lag))
    assert lag == pytest.approx(true_lag, abs=0.003) and f1 == 1.0


def test_metric_sanity_all_pass_on_real_like_truth():
    checks = ps.metric_sanity(_grid(100, step=0.23))
    assert checks and all(c["ok"] for c in checks), [c for c in checks if not c["ok"]]


def test_score_input_applies_lag_and_scores_vs_oracle():
    ref = _grid(40)
    oracle = ps.shift(ref, -0.2)  # transcriptions run 0.2 s early against the chart clock
    est = oracle[::2]
    s = ps.score_input(ref, est, oracle, lag=0.2)
    assert s["exact"]["onset_f1"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["vs_oracle"]["onset_f1"] == pytest.approx(2 / 3, abs=1e-3)
    assert s["count_ratio"] == 0.5
    assert s["onset_f1_check"] == pytest.approx(s["exact"]["onset_f1"], abs=1e-4)


def test_best_octave_recovers_chart_transposition():
    ref = _grid(50)
    assert ps.best_octave(ref, ps.transpose(ref, 24)) == -2
    assert ps.best_octave(ref, ps.transpose(ref, -12)) == 1
    assert ps.best_octave(ref, ref) == 0
    assert ps.best_octave(ref, []) == 0


def _write_pro_keys(path: Path) -> None:
    mf = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM: 1 beat = 0.5 s
    tempo.append(mido.MetaMessage("set_tempo", tempo=1000000, time=960))  # 60 BPM from 1.0 s
    keys = mido.MidiTrack()
    keys.append(mido.MetaMessage("track_name", name="PART REAL_KEYS_X", time=0))
    keys.append(mido.Message("note_on", note=0, velocity=100, time=0))  # range shift marker
    keys.append(mido.Message("note_on", note=60, velocity=100, time=0))
    keys.append(mido.Message("note_off", note=60, velocity=0, time=480))  # 0.0-0.5
    keys.append(mido.Message("note_on", note=116, velocity=100, time=0))  # overdrive marker
    keys.append(mido.Message("note_on", note=72, velocity=100, time=480))  # 1.0
    keys.append(mido.Message("note_on", note=72, velocity=0, time=480))  # ends 2.0 (60 BPM)
    keys.append(mido.Message("note_on", note=48, velocity=90, time=0))  # left open
    keys.append(mido.Message("note_off", note=0, velocity=0, time=480))  # track ends 3.0
    hard = mido.MidiTrack()
    hard.append(mido.MetaMessage("track_name", name="PART REAL_KEYS_H", time=0))
    hard.append(mido.Message("note_on", note=50, velocity=100, time=0))
    hard.append(mido.Message("note_off", note=50, velocity=0, time=100))
    mf.tracks += [tempo, keys, hard]
    mf.save(str(path))


def test_pro_keys_parser(tmp_path):
    p = tmp_path / "notes.mid"
    _write_pro_keys(p)
    notes = pro_keys_notes(p)
    assert [(round(a, 3), round(b, 3), n) for a, b, n in notes] == [
        (0.0, 0.5, 60),
        (1.0, 2.0, 72),
        (2.0, 3.0, 48),
    ]
    assert [n for _, _, n in pro_keys_notes(p, "H")] == [50]


def test_stratified_order_prefix_is_balanced():
    songs = [{"id": f"s{i}", "tier": 1 if i < 30 else 2} for i in range(90)]
    order = ps.stratified_order(songs, seed=1)
    assert sorted(s["id"] for s in order) == sorted(s["id"] for s in songs)
    first = order[:30]
    assert sum(s["tier"] == 1 for s in first) == 10
    assert order == ps.stratified_order(songs, seed=1)


def _rec(song, mix_f1, stem_f1, ds="ch"):
    def inp(f1):
        sc = {"onset_f1": f1, "onset_p": f1, "onset_r": f1, "full_f1": f1 / 2,
              "n_ref": 10, "n_est": 10}  # fmt: skip
        return {"exact": sc, "octave": sc, "pc": sc, "vs_oracle": sc, "count_ratio": 1.0, "onset_f1_check": f1,
                "transcribe": {"runtime_s": 1.0, "audio_seconds": 60.0, "peak_vram_mb": 900}}  # fmt: skip

    return {"dataset": ds, "song_id": song, "meta": {"tier": 1}, "n_truth": 10, "lag_s": 0.0,
            "oracle_best_lag_s": 0.0,
            "inputs": {ps.MIX: inp(mix_f1), "6s piano": inp(stem_f1), ps.ORACLE: inp(0.9)}}  # fmt: skip


def test_aggregate_paired_deltas_and_report():
    recs = [_rec(f"s{i}", 0.2, 0.2 + 0.01 * (i + 1)) for i in range(6)]
    recs.append(_rec("s9", 0.5, 0.4))
    inputs = [ps.MIX, "6s piano", ps.ORACLE]
    summ = ps.aggregate(recs, inputs)
    d = summ["ch"]["inputs"]["6s piano"]["delta_vs_mix.exact.onset_f1"]
    assert d["n"] == 7 and d["better"] == 6 and d["worse"] == 1
    assert summ["ch"]["inputs"][ps.MIX]["transcribe"]["s_per_audio_min"] == 1.0
    md = ps.render_markdown(summ, recs, inputs, {"generated": "x", "sanity": {"checks": []}})
    assert "| s9 |" in md and "onset F1 (pitch class)" in md


def test_cli_registers(capsys):
    from t2.cli import main

    with pytest.raises(SystemExit):
        main(["bench", "piano-stem", "--help"])
    assert "oracle" in capsys.readouterr().out
