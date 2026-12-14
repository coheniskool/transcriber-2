"""S7d: feature parity, the `reduce` contract, the band guard, AC-S11 and the training pipeline."""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from t2 import config
from t2.bench import sets
from t2.schema import (
    Chart,
    DrumHit,
    Note,
    NoteFlag,
    Span,
    SpanKind,
    TempoChange,
    TempoMap,
    Track,
)
from t2.style import reducer as R
from t2.style import reducer_features as F
from t2.style import reducer_train as T
from t2.style.reduction_dataset import _rows, _song_meta, _spans, pairs_from_chart

RES = 192


def _note(tick: int, lane: int, sus: int = 0, flags=()) -> Note:
    t = tick / (RES * 2)
    return Note(
        onset=t, offset=t + sus / (RES * 2), lane=lane, tick=tick, tick_end=tick + sus,
        kind="strum", flags=tuple(flags),
    )  # fmt: skip


def _fret(part: str = "guitar", n: int = 160) -> Track:
    notes = []
    for i in range(n):
        tick = i * RES // 2
        notes.append(_note(tick, (i * 3) % 5, sus=48 if i % 7 == 0 else 0))
        if i % 4 == 0:
            notes.append(_note(tick, ((i * 3) + 1) % 5))
    notes.append(_note(n * RES // 2, 7, flags=[NoteFlag.OPEN]))
    return Track(
        part=part, difficulty="expert", notes=notes, settings={"hopo_threshold_ticks": 65},
        spans=[Span(SpanKind.STAR_POWER, 0.0, 2.0, tick=0, tick_end=768)],
    )  # fmt: skip


def _drums(n: int = 160) -> Track:
    hits = []
    for i in range(n):
        tick = i * RES // 2
        t = tick / (RES * 2)
        hits.append(DrumHit(time=t, lane=2, cymbal=True, tick=tick))
        if i % 2 == 0:
            hits.append(DrumHit(time=t, lane=(i // 2) % 2, tick=tick))
        if i % 9 == 0:
            hits.append(DrumHit(time=t, lane=4, tick=tick, flags=(NoteFlag.DOUBLE_KICK,)))
    return Track(part="drums", difficulty="expert", hits=hits)


def _chart(*tracks: Track, bpm: float = 120.0) -> Chart:
    tempo = TempoMap(tempos=[TempoChange(0.0, bpm, 0)], resolution=RES)
    return Chart(tempo=tempo, tracks=list(tracks), format="chart", meta={"name": "x"})


def _lower(track: Track, to: str, step: int) -> Track:
    """A made-up human reduction: every `step`-th onset goes, lanes shift down on the rest."""
    if track.part == "drums":
        ticks = sorted({h.tick for h in track.hits})
        keep = {t for i, t in enumerate(ticks) if i % step}
        return Track(
            part="drums", difficulty=to,
            hits=[h for h in track.hits if h.tick in keep and NoteFlag.DOUBLE_KICK not in h.flags],
        )  # fmt: skip
    ticks = sorted({n.tick for n in track.notes})
    keep = {t for i, t in enumerate(ticks) if i % step}
    low: dict[int, Note] = {}
    for n in track.notes:
        if n.tick in keep and n.tick not in low:
            m = copy.copy(n)
            m.lane = min(n.lane, 3)
            low[n.tick] = m
    return Track(part=track.part, difficulty=to, notes=list(low.values()))


def _full(part_track: Track) -> Chart:
    hard = _lower(part_track, "hard", 5)
    medium = _lower(hard, "medium", 3)
    easy = _lower(medium, "easy", 2)
    return _chart(part_track, hard, medium, easy)


@pytest.fixture(scope="module")
def trained(tmp_path_factory) -> Path:
    """The real pipeline on a few synthetic songs: jsonl -> features -> fit -> artifacts."""
    root = tmp_path_factory.mktemp("reducer")
    songs = {
        f"S{i}": [_full(_fret(n=150 + i)), _full(_fret("bass", 140 + i)), _full(_drums(150 + i)),
                  _full(_fret("keys", 130 + i))]
        for i in range(5)
    }  # fmt: skip
    data = root / "train.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8") as fh:
        for alias, charts in songs.items():
            for chart in charts:
                for p in pairs_from_chart(chart):
                    row = {"alias": alias, "split": "train", "tier": 1, **_song_meta(chart), **p}
                    fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    features = root / "features"
    features.mkdir()
    for part in R.MODEL_PARTS:
        info = T.build_part(part, T.read_songs(data, part), set(songs), features)
        assert info["songs"] == 5 and info["counts"]["hard"]["pairs"] == 5
    T.fit_all(features, root)
    (root / "bands.json").write_text(json.dumps({"bands": {}}), encoding="utf-8")
    (root / "manifest.json").write_text(
        json.dumps({"version": "v1", "gate_version": "gate-v3", "settings": {}}), encoding="utf-8"
    )
    return root


def _events(chart: Chart, part: str, to: str) -> set[int]:
    t = chart.track(part, to)
    return {g.tick for g in [*t.notes, *t.hits]}


@pytest.mark.parametrize("ar", [False, True])
def test_reduce_contract(trained, ar):
    keys = [f"{p}-{t}" for p in R.MODEL_PARTS for t in R.TARGETS]
    bundle = R.Bundle(trained, settings={k: {"ar": ar} for k in keys})
    expert = _chart(_fret(), _fret("bass"), _drums(), _fret("guitar_coop"), Track(part="vocals",
                    difficulty="expert", notes=[_note(0, 0)]))  # fmt: skip
    before = copy.deepcopy(expert)
    prev = expert
    for to in R.TARGETS:
        out = R.reduce(expert, to, bundle)
        assert expert == before  # not mutated
        assert out == R.reduce(expert, to, bundle)  # deterministic
        assert out.tempo is expert.tempo and out.meta == expert.meta and out.meta is not expert.meta
        assert {t.part for t in out.tracks} == {"guitar", "bass", "drums", "guitar_coop"}
        assert all(t.difficulty == to for t in out.tracks)
        for t in out.tracks:
            assert _events(out, t.part, to) <= _events(prev, t.part, prev_diff(to))
            assert not any(NoteFlag.DOUBLE_KICK in h.flags for h in t.hits)
            assert len(t.notes) + len(t.hits) > 0
        prev = out
    # training targets use lanes 0-3 below Expert, so the vocabulary allows no others
    easy = R.reduce(expert, "easy", bundle)
    assert {n.lane for n in easy.track("guitar", "easy").notes} <= {0, 1, 2, 3}


def prev_diff(to: str) -> str:
    return R.ORDER[R.ORDER.index(to) - 1]


def test_reduce_errors(trained, tmp_path):
    bundle = R.Bundle(trained)
    chart = _chart(_fret())
    with pytest.raises(ValueError):
        R.reduce(chart, "expert", bundle)
    with pytest.raises(ValueError):
        R.reduce(Chart(tempo=TempoMap(), tracks=chart.tracks), "hard", bundle)
    bad = copy.deepcopy(chart)
    bad.tracks[0].notes[3].tick = None
    with pytest.raises(ValueError):
        R.reduce(bad, "hard", bundle)
    with pytest.raises(FileNotFoundError, match="keep-guitar-hard"):
        R.reduce(chart, "hard", R.Bundle(tmp_path))


def test_env_overrides_model_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("T2_REDUCER_DIR", str(tmp_path))
    assert R.reducer_dir() == tmp_path


def test_default_table_dispatch(trained):
    expert = _chart(_fret(), _drums(), _fret("guitar_coop"))
    out = R.reduce_default(expert, "easy")  # committed table: STRUM for guitar and drums Easy
    assert [t.part for t in out.tracks] == ["guitar", "drums", "guitar_coop"]
    assert out.tracks[0] == R.REDUCERS["strum"](_chart(_fret()), "easy").tracks[0]
    same = R.reduce_default(expert, "hard", {"guitar": {"hard": "identity"}})
    assert len(same.tracks[0].notes) == len(expert.tracks[0].notes)


def test_batched_ar_decode_equals_greedy():
    """The fixed-point decoder must give the sequence a one-at-a-time greedy decode gives."""

    class Chain:
        classes_ = np.array([1, 2, 4, 8])

        def predict_proba(self, X):
            prev, delta = X[:, -2], np.nan_to_num(X[:, -1])
            at = np.where(prev < 0, 0, np.log2(np.maximum(prev, 1)) + 1 + delta).astype(int) % 4
            return np.eye(4)[at]

    meta = _song_meta(_chart())
    preps = []
    for n in (40, 57):
        u = F.unit_features("guitar", _rows(_fret(n=n)), res=meta["res"], tempos=meta["tempos"],
                            ts=meta["ts"])  # fmt: skip
        preps.append(R.Prepared(_fret(n=n), u, np.ones(len(u.X))))
    keeps = [np.arange(p.units.n_onsets) % 5 != 0 for p in preps]
    got = R.choose_shapes(preps, keeps, Chain(), True)
    for p, keep, shapes in zip(preps, keeps, got, strict=True):
        prev, prev_low = -1, np.nan
        for i in np.flatnonzero(keep):
            row = np.r_[p.units.X[i], prev, p.units.o_low[i] - prev_low][None, :]
            want = R._masked_shapes(Chain(), row, p.units.o_size[i : i + 1])[0]
            assert shapes[i] == want
            prev, prev_low = want, p.units.o_low[i]
        assert (shapes[~keep] == -1).all()


def test_band_guard_holds_density():
    meta = _song_meta(_chart())
    u = F.unit_features("drums", _rows(_drums()), res=meta["res"], tempos=meta["tempos"],
                        ts=meta["ts"])  # fmt: skip
    p = np.random.default_rng(0).uniform(size=len(u.X))
    prep = R.Prepared(_drums(), u, p)

    def density(mask):
        return len(set(u.onset[mask])) / u.duration_s

    free = R.keep_mask(prep, R.Setting(tau=0.5, guard=False), {"density": [0.1, 0.2]})
    assert (free == (p >= 0.5)).all()
    low = R.keep_mask(prep, R.Setting(tau=0.99), {"density": [2.0, 3.0]})
    assert 2.0 <= density(low) <= 2.0 + 1 / u.duration_s
    high = R.keep_mask(prep, R.Setting(tau=0.01), {"density": [0.5, 1.0]})
    assert density(high) <= 1.0
    all_in = R.keep_mask(prep, R.Setting(tau=0.99), {"density": [99.0, 100.0]})
    assert density(all_in) == u.n_onsets / u.duration_s  # cannot keep more than the source has


def test_hard_keeps_forcing_and_resolves_hopo():
    notes = [_note(0, 0), _note(48, 1), _note(96, 2, flags=[NoteFlag.FORCE_FLIP]), _note(600, 3)]
    src = Track(part="guitar", difficulty="expert", notes=notes,
                settings={"hopo_threshold_ticks": 65})  # fmt: skip
    meta = _song_meta(_chart(src))
    u = F.unit_features("guitar", _rows(src), res=RES, tempos=meta["tempos"], ts=meta["ts"])
    prep = R.Prepared(src, u, np.ones(4))
    shapes = np.array([1, 2, 4, 8])
    hard = R.build_track(prep, np.ones(4, bool), shapes, "hard")
    assert [n.kind for n in hard.notes] == ["strum", "hopo", "strum", "strum"]
    medium = R.build_track(prep, np.ones(4, bool), shapes, "medium")
    assert all(n.kind == "strum" and not n.flags for n in medium.notes)


@pytest.mark.parametrize("part", ["guitar", "drums"])
def test_feature_parity_rows_against_track(part):
    """Training builds features from S7b rows (JSON round trip), inference from the parsed track."""
    track = _fret() if part == "guitar" else _drums()
    chart = _full(track)
    row = json.loads(json.dumps({**_song_meta(chart), **pairs_from_chart(chart)[0]}))
    a = F.unit_features(part, row["from"], res=row["res"], tempos=row["tempos"], ts=row["ts"],
                        spans=row["src_spans"])  # fmt: skip
    meta = _song_meta(chart)
    b = F.unit_features(part, _rows(track), res=meta["res"], tempos=meta["tempos"], ts=meta["ts"],
                        spans=_spans(track))  # fmt: skip
    np.testing.assert_array_equal(a.X, b.X)
    assert a.X.shape[1] == len(F.DRUM_NAMES if part == "drums" else F.FRET_NAMES)


def test_feature_parity_on_real_train_songs():
    data = config.data_root() / "style" / "reduction"
    if not (data / "train.jsonl.gz").is_file():
        pytest.skip("S7b dataset not on this machine")
    from t2.style.reduction_dataset import make_loader

    aliases = json.loads((data / "aliases.json").read_text(encoding="utf-8"))
    load = make_loader(config.datasets_dir() / "ch-index.parquet")
    checked = 0
    for alias, pairs in T.read_songs(data / "train.jsonl.gz", "guitar"):
        chart = load({"id": aliases[alias]})
        row = pairs["hard"]
        track = chart.track("guitar", "expert")
        meta = _song_meta(chart)
        a = F.unit_features("guitar", row["from"], res=row["res"], tempos=row["tempos"],
                            ts=row["ts"], spans=row["src_spans"])  # fmt: skip
        b = F.unit_features("guitar", _rows(track), res=meta["res"], tempos=meta["tempos"],
                            ts=meta["ts"], spans=_spans(track))  # fmt: skip
        np.testing.assert_array_equal(a.X, b.X)
        checked += 1
        if checked == 3:
            break
    assert checked == 3


def test_disjoint_check():
    m = {"reducer-dev": {"ids": ["a"]}, "reducer-locked": {"ids": ["b"]}}
    T.check_disjoint(["c"], m)
    with pytest.raises(ValueError, match="training songs"):
        T.check_disjoint(["a"], m)
    with pytest.raises(ValueError, match="both"):
        T.check_disjoint([], {"reducer-dev": {"ids": ["a"]}, "reducer-locked": {"ids": ["a"]}})


def test_no_train_song_in_the_frozen_manifests():
    """AC-S11 on the real files (ids only; nothing is scored)."""
    data = config.data_root()
    if not (data / "sets" / "r13" / "reducer-locked.json").is_file():
        pytest.skip("R13 manifests not on this machine")
    aliases = json.loads(
        (data / "style" / "reduction" / "aliases.json").read_text(encoding="utf-8")
    )
    train = [aliases[a] for a, _ in T.read_songs(data / "style" / "reduction" / "train.jsonl.gz",
                                                 "guitar")]  # fmt: skip
    manifests = {
        n: sets.load_manifest(data / "sets" / "r13" / f"{n}.json")
        for n in ("reducer-dev", "reducer-locked")
    }
    T.check_disjoint(train, manifests)


def test_weights_subsample_and_vocabulary():
    g = np.array([0, 0, 0, 0, 1, 1])
    w = T.weights(g)
    assert w[g == 0].sum() == pytest.approx(w[g == 1].sum()) and w.mean() == pytest.approx(1)
    at = T.subsample(g, 0.5)
    assert np.bincount(g[at]).tolist() == [2, 1]
    ys = np.array([1] * 2000 + [2])
    assert T.vocabulary(ys).tolist() == [1]
    assert T.grid("drums")[0] == R.Setting() and len(T.grid("drums")) == 18
    assert len(T.grid("guitar")) == 36


def test_tuning_runs_once_per_step(trained):
    bundle = R.Bundle(trained, settings={})
    charts = [_full(_fret(n=120)), _full(_fret(n=131))]
    done = T.tune_part("guitar", charts, bundle, {})
    assert set(done) == {"guitar-hard", "guitar-medium", "guitar-easy"}
    done["guitar-hard"]["setting"]["tau"] = 0.7
    again = T.tune_part("guitar", charts, bundle, copy.deepcopy(done))
    assert again == done
