"""T18b: labels, windows, LOSO, reasons, round trips, difficulty legalising (synthetic data only)."""

import json

import numpy as np

from t2.bench.canon import Gem
from t2.charts.difficulties import legal_lanes, legalise
from t2.review import model as md
from t2.review.common import Window, make_windows
from t2.review.features import FEATURES, analyse_stem
from t2.review.flags import add_review_events, info_spans, model_block, runs_of, write_review
from t2.review.labels import match_gems, window_labels
from t2.schema.analysis import ReviewSpan
from t2.schema.events import KICK, Chart, DrumHit, TempoChange, TempoMap, TimeSignature, Track


def test_match_one_of_each_kind():
    ref = [Gem(1.0, 0), Gem(2.0, 1), Gem(3.0, 2)]
    pred = [Gem(1.02, 0), Gem(2.01, 3), Gem(5.0, 0)]
    kinds = sorted(k for k, _ in match_gems(ref, pred))
    assert kinds == ["correct", "extra", "missed", "wrong_lane"]


def test_window_labels_apply_the_offset():
    w = [Window(0, 1, 0.0, 10.0), Window(1, 2, 10.0, 20.0)]
    # audio = chart + 10: chart 1.0 is audio 11.0 (second window), audio 2.0 is an extra in the first
    rows = window_labels(w, [Gem(1.0, 0)], [Gem(11.0, 0), Gem(2.0, 0)], 10.0)
    assert (rows[0]["extra"], rows[0]["errors"], rows[0]["opps"]) == (1, 1, 1)
    assert (rows[1]["correct"], rows[1]["errors"], rows[1]["opps"]) == (1, 0, 1)


def test_windows_across_a_time_signature_change():
    res = 480
    tm = TempoMap(
        tempos=[TempoChange(0.0, 120.0, 0)],
        resolution=res,
        time_signatures=[TimeSignature(0.0, 4, 4, 0), TimeSignature(8.0, 3, 4, 16 * res)],
    )
    w = make_windows(Chart(tempo=tm), tm.seconds_at(28 * res + 100))
    assert [(x.start_tick / res, x.end_tick / res) for x in w[:3]] == [(0, 8), (8, 16), (16, 22)]
    # the last partial window is under one bar, so it joins the one before
    assert w[-1].end_tick == 28 * res + 100 and w[-1].start_tick == 22 * res


def _songs(n=4, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        X = rng.normal(size=(40, len(FEATURES)))
        opps = np.full(40, 10.0)
        errors = np.clip(np.round(3 - 2 * X[:, 0] + rng.normal(size=40)), 0, 10)
        out.append(md.Song(f"s{i}", X, errors, opps))
    return out


def test_loso_never_trains_on_the_held_out_song():
    songs = _songs()
    held = md.loso(songs)
    assert [h["id"] for h in held] == [s.id for s in songs]
    for h in held:
        assert h["id"] not in h["train_ids"] and len(h["train_ids"]) == len(songs) - 1
    assert md.lift(held[0]["flagged"], songs[0].errors, songs[0].opps) > 1


def test_model_round_trip_and_reason_ranking(tmp_path):
    songs = _songs()
    m = md.fit(songs)
    path = tmp_path / "m.json"
    md.save_model({"parts": {"drums": m}}, path)
    again = md.load_model(path)["parts"]["drums"]
    np.testing.assert_allclose(md.predict(again, songs[0].X), md.predict(m, songs[0].X))

    hand = {"features": ["conf_min", "bk_extra", "tempo_dis", "log_n"], "mean": [0.0] * 4,
            "sd": [1.0] * 4, "coef": [1.0, 3.0, 0.5, 9.0]}  # fmt: skip
    X = np.zeros((2, len(FEATURES)))
    for f in hand["features"]:
        X[:, FEATURES.index(f)] = 1.0
    codes, contrib = md.reasons(hand, X)
    assert codes == ["backend_disagreement", "low_model_confidence"]  # size is never a reason
    assert contrib == {"bk_extra": 3.0, "conf_min": 1.0}


def test_review_block_round_trip_and_events(tmp_path):
    m = {**md.fit(_songs()), "status": "experimental"}
    X = _songs(seed=2)[0].X
    w = [Window(i * 100, (i + 1) * 100, float(i), float(i + 1)) for i in range(40)]
    block = model_block(m, X, w)
    assert block["spans"] and len(block["windows"]) == 40
    assert runs_of([True, True, False, True]) == [(0, 2), (3, 4)]
    review = {"parts": {"drums": block}}
    assert json.loads(write_review(review, tmp_path).read_text()) == review
    chart = Chart(tempo=TempoMap(tempos=[TempoChange(0.0, 120.0, 0)], resolution=480))
    add_review_events(chart, review)
    assert chart.events[0].text.startswith("t2review drums ")


def test_info_spans_drop_low_confidence_only_with_a_model():
    spans = [
        ReviewSpan("chart.drums.expert", 1, 2, "x", flags=("low_confidence",)),
        ReviewSpan("chart.drums.expert", 3, 4, "x", flags=("chart_edit",)),
        ReviewSpan("chart.bass.expert", 5, 6, "x", flags=("chart_edit",)),
    ]
    assert [s["start_s"] for s in info_spans(spans, "drums", True)] == [3]
    assert [s["start_s"] for s in info_spans(spans, "drums", False)] == [1, 3]


def test_forbidden_gems_move_or_drop():
    assert legal_lanes([4], "medium") == {4: 3}
    assert legal_lanes([2, 4], "medium") == {2: 1, 4: 3}
    assert legal_lanes([0, 3], "medium") == {0: 1, 3: 3}
    assert legal_lanes([0, 4], "hard") == {0: 1, 4: 4}
    assert legal_lanes([0, 3], "easy") == {0: 0, 3: 2}
    hits = [DrumHit(0.0, lane, tick=0) for lane in (KICK, 1, 2)]
    track, log = legalise(Track("drums", "easy", hits=hits))
    assert [h.lane for h in track.hits] == [1, 2] and log["kick_under_two_pads_dropped"] == 1


def test_stem_analysis_finds_clicks():
    y = np.zeros(22050 * 3, dtype=np.float32)
    for t in (0.5, 1.5, 2.5):
        y[int(t * 22050) : int(t * 22050) + 200] = 0.8
    info = analyse_stem(y)
    assert len(info.onsets) == 3 and abs(info.onsets[1] - 1.5) < 0.05


def test_t18_current_reads_adapter_block_of_real_analysis(tmp_path):
    """T18b: real analysis.json keeps adapter_version and confidence under by.settings.adapter."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import t18_dev_run

    from t2.detect import drums, guitar_bass

    def part(status, version, problem=None):
        adapter = {"adapter_version": version, "confidence": {"source": "strum_probe", "coverage": 1.0, "problem": problem}}
        return {"status": status, "by": {"detector": "x", "settings": {"tempo_bpm": 110.0, "adapter": adapter}}}

    parts = {
        "drums": part("ok", drums.ADAPTER_VERSION),
        "guitar": part("ok", guitar_bass.ADAPTER_VERSION),
        "bass": part("ok", guitar_bass.ADAPTER_VERSION),
    }
    (tmp_path / "analysis.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
    assert t18_dev_run.current(tmp_path) is True

    parts["bass"] = part("ok", "0")
    (tmp_path / "analysis.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
    assert t18_dev_run.current(tmp_path) is False
