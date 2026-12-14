"""S6c: the mutation harness, the priors post-processor and the AC-S6 evaluation, on synthetic data."""

import json
from collections import Counter

import pytest

from t2.bench.offsets import OffsetRecord
from t2.charts import scan
from t2.style import apply_priors, mutation_harness, mutations, priors_effect

RES = apply_priors.RES


# ── Mutation harness ────────────────────────────────────────────────────────────


def test_harness_catches_published_and_reports_a_miss(tmp_path):
    spec = mutations.load_spec()
    one = {**spec, "published": spec["published"][:3]}
    rows = mutation_harness.run_published(one, tmp_path)
    assert [r["caught"] for r in rows] == [True, True, True]
    harmless = {k: v for k, v in spec["published"][0].items() if k not in ("add", "remove", "drop")}
    miss = mutation_harness.run_published({**spec, "published": [harmless]}, tmp_path)
    assert miss[0]["caught"] is False and "mutated 0" in miss[0]["failures"][0]


def test_harness_mined_record_on_every_target(tmp_path):
    from t2.style import mine

    check = next(c for c in mine.all_checks() if c.template)
    record = {
        "id": "mined.a.b.c",
        "template": check.template,
        "check": check.check,
        "scope": check.scope,
        "instrument": list(check.instruments[:1]),
        "difficulty": list(check.difficulties[:2]),
        "applies_when": check.applies_when,
        "params": check.params,
    }
    spec = mutations.load_spec()
    [row] = mutation_harness.run_mined([record], spec, tmp_path)
    assert row["caught"] and row["targets"] == len(record["difficulty"])
    [bad] = mutation_harness.run_mined([{**record, "check": "no such check"}], spec, tmp_path)
    assert bad["caught"] is False and "KeyError" in bad["failures"][0]


def test_harness_scan_codes(tmp_path, monkeypatch):
    class Result:
        def __init__(self, codes):
            self.codes = codes

        def by_code(self):
            return dict.fromkeys(self.codes, 1)

    spec = mutations.load_spec()
    entry = next(e for e in spec["scan"])
    monkeypatch.setattr(
        scan,
        "scan_chart_folder",
        lambda folder: Result(entry["scan"] if folder.name == "mutated" else []),
    )
    spec = {**spec, "published": [], "scan": [entry]}
    rows = mutation_harness.run_scan(spec, tmp_path)
    assert rows and all(r["caught"] for r in rows)
    result = {"published": [], "mined": [], "scan": rows}
    assert mutation_harness.summarise(result)["scan"] == {"total": len(rows), "caught": len(rows)}
    assert "## Misses\n\nnone" in mutation_harness.markdown(result)


# ── STRUM output -> chart ───────────────────────────────────────────────────────


def _analysis(notes=(), hits=(), bpm=120.0, tempo=None):
    def det(value):
        return {
            "status": "ok",
            "value": value,
            "by": {"settings": {"tempo_bpm": bpm, "phase_offset_ms": 0.0}},
        }

    return {
        "song": {"tempo": tempo or {"status": "pending", "value": None}},
        "parts": {"guitar": det({"notes": list(notes)}), "drums": det({"hits": list(hits)})},
    }


def _note(t, lane=0, length=0.0, conf=0.9):
    return {"onset": t, "offset": t + length, "lane": lane, "confidence": conf}


def test_tempo_from_beats_puts_tick_zero_on_a_beat():
    value = {"tempos": [{"time": 1.2, "bpm": 120.0}, {"time": 1.7, "bpm": 100.0}]}
    tm = apply_priors.tempo_of(_analysis(tempo={"status": "ok", "value": value}))
    assert [c.tick for c in tm.tempos] == [0, 4 * RES]  # 3 beats of lead-in, then one beat
    assert tm.seconds_at(3 * RES) == pytest.approx(1.2)
    assert tm.tick_at(1.7) == 4 * RES


def test_raw_chart_snaps_and_cuts_short_sustains():
    a = _analysis(
        notes=[_note(0.502, length=0.1), _note(1.0, length=1.0)],
        hits=[{"time": 0.26, "lane": 1, "cymbal": False}, {"time": 0.261, "lane": 1}],
    )
    chart = apply_priors.raw_chart(a)
    first, second = chart.track("guitar", "expert").notes
    assert (first.tick, first.tick_end) == (RES, RES)  # 0.2-beat length is under the cutoff
    assert second.tick_end - second.tick == 2 * RES
    [hit] = chart.track("drums", "expert").hits  # two hits on one tick and lane are one
    assert hit.tick == 96 and hit.time == pytest.approx(0.25)


def test_snap_is_32nd_or_16th_triplet():
    assert [apply_priors.snap(t) for t in (25, 30, 1, -3)] == [24, 32, 0, 0]


# ── Priors post-processor ───────────────────────────────────────────────────────


def _priors(**bands):
    """{part: {feature: (p10, p90)}} as a priors.json with pooled numbers only."""
    parts = {}
    for part, feats in bands.items():
        stats = {f: [100, lo, lo, lo, hi, hi, hi] for f, (lo, hi) in feats.items()}
        parts[part] = {"expert": {"pooled": {"n_songs": 100, "features": stats}, "slices": {}}}
    return {"parts": parts}


def _apply(analysis, **bands):
    raw = apply_priors.raw_chart(analysis)
    before = [(n.tick, n.lane, n.tick_end) for n in raw.track("guitar", "expert").notes]
    post, changes = apply_priors.apply_priors(raw, _priors(**bands), genre="Rock")
    assert [(n.tick, n.lane, n.tick_end) for n in raw.track("guitar", "expert").notes] == before
    return raw, post, changes


def test_a_chart_inside_the_band_is_unchanged():
    a = _analysis(notes=[_note(i * 0.5) for i in range(16)])
    raw, post, changes = _apply(a, guitar={"grid_32nd": (0, 0.1), "density_per_beat": (0, 2)})
    assert changes["guitar"] == {}
    assert post.track("guitar", "expert").notes == raw.track("guitar", "expert").notes


def test_grid_excess_moves_to_the_coarser_grid():
    # 4 quarter notes and 4 notes one 32nd (0.0625 s) late
    a = _analysis(
        notes=[_note(i * 0.5) for i in range(4)] + [_note(2 + i * 0.5625) for i in (0, 2)]
    )
    a["parts"]["guitar"]["value"]["notes"] += [_note(4.0625), _note(5.0625)]
    _, post, changes = _apply(a, guitar={"grid_32nd": (0, 0.0)})
    assert changes["guitar"]["grid_32nd_moved"] > 0
    assert all(n.tick % (RES // 4) == 0 for n in post.track("guitar", "expert").notes)


def test_density_and_chords_drop_the_least_confident():
    notes = [_note(i * 0.5, lane=0, conf=0.9) for i in range(8)]
    notes += [_note(0.25 + i * 0.5, lane=1, conf=0.1) for i in range(8)]
    notes += [_note(0.0, lane=2, conf=0.5), _note(0.5, lane=2, conf=0.5)]
    _, post, changes = _apply(
        _analysis(notes=notes), guitar={"density_per_beat": (0, 1.0), "chord_rate": (0, 0.0)}
    )
    out = post.track("guitar", "expert").notes
    assert all(n.lane == 0 for n in out)
    assert changes["guitar"]["density_dropped"] > 0
    assert changes["guitar"]["chord_rate_gems_dropped"] == 2


def test_sustain_rules():
    notes = [_note(0.0, length=0.95), _note(1.0, length=0.2), _note(2.0, length=1.0)]
    _, post, changes = _apply(
        _analysis(notes=notes),
        guitar={"sustain_len_beats_p05": (0.5, 1), "release_gap_beats_p05": (0.25, 0.5)},
    )
    first, short, _ = post.track("guitar", "expert").notes
    assert first.tick_end == short.tick - RES // 4
    assert short.tick_end == short.tick
    assert changes["guitar"] == {"sustain_gap_trimmed": 1, "sustain_short_removed": 1}


def test_drum_hands():
    hits = [{"time": 0.0, "lane": ln, "confidence": c} for ln, c in ((0, 0.9), (1, 0.8), (2, 0.7))]
    hits.append({"time": 0.0, "lane": 3, "confidence": 0.1})
    raw = apply_priors.raw_chart(_analysis(hits=hits))
    post, changes = apply_priors.apply_priors(raw, _priors(drums={"max_hands": (2, 2)}), genre=None)
    assert [h.lane for h in post.track("drums", "expert").hits] == [0, 1, 2]
    assert changes["drums"] == {"hands_dropped": 1}


# ── Selection and evaluation ────────────────────────────────────────────────────


def test_select_skips_excluded_ungated_and_other_splits():
    def song(i, artist, split="test", tier=1):
        return {"id": i, "artist": artist, "split": split, "tier": tier}

    gold = [song("a", "X"), song("b", "X"), song("c", "Y"), song("locked", "Z"),
            song("t", "W", split="train"), song("t2", "V", tier=2), song("bad", "U")]  # fmt: skip
    gate = [
        {"id": s["id"], "instrument": p, "status": "screened"}
        for s in gold
        for p in ("drums", "guitar", "bass")
        if not (s["id"] == "bad" and p == "bass")
    ]
    assert priors_effect.select(gold, gate, {"locked"}, 10) == ["a", "b", "c"]
    two = priors_effect.select(gold, gate, {"locked"}, 2)
    assert "c" in two and len(two) == 2  # one per artist before a second from any


class _Cache:
    def get(self, key):
        return OffsetRecord(a=0.0)

    def put(self, key, rec):
        raise AssertionError("not reached")


def _song(tmp_path, i, step, lane):
    """A synthetic song folder (official chart) and its matching STRUM output."""
    chart_dir = tmp_path / f"song{i}"
    chart_dir.mkdir()
    ticks = range(0, 64 * RES, step)
    notes = "".join(f"  {t} = N {lane} 0\n" for t in ticks)
    (chart_dir / "notes.chart").write_text(
        f"[Song]\n{{\n  Resolution = {RES}\n}}\n[SyncTrack]\n{{\n  0 = TS 4\n  0 = B 120000\n}}\n"
        f"[Events]\n{{\n}}\n[ExpertSingle]\n{{\n{notes}}}\n",
        encoding="utf-8",
    )
    (chart_dir / "song.ini").write_text("[song]\nname = x\n", encoding="utf-8")
    (chart_dir / "song.ogg").write_bytes(b"not audio")
    a = _analysis(notes=[_note(t / RES * 0.5, lane=lane) for t in ticks])
    del a["parts"]["drums"]
    path = tmp_path / f"analysis{i}.json"
    path.write_text(json.dumps(a), encoding="utf-8")
    return {"id": f"s{i}", "chart": str(chart_dir), "chart_format": "chart", "genre": "Rock",
            "analysis": str(path), "mix": str(chart_dir / "song.ogg")}  # fmt: skip


def test_evaluate_and_aggregate(tmp_path):
    results = [
        priors_effect.evaluate_song(
            _song(tmp_path, i, step, i % 5), _priors(guitar={}), cache=_Cache()
        )
        for i, step in enumerate((RES, RES // 2, 2 * RES, RES // 4))
    ]
    r = results[0]
    assert r["tracks"] == [("guitar", "expert")]
    assert r["distance"]["raw"] == 0.0 and r["f1"]["raw"]["guitar"]["50"] == 1.0
    rep = priors_effect.aggregate(results)
    assert rep["specificity"]["raw"]["holds"] and rep["checks"]["f1_holds"]
    assert not rep["passes"]  # nothing changed, and under 10 songs
    assert rep["checks"]["enough_songs"] is False and rep["changes"] == {"guitar": {}}
    json.dumps(rep)
    assert "Overall: **FAIL**" in priors_effect.markdown(rep)
    assert Counter(r["id"] for r in rep["songs"]) == Counter(f"s{i}" for i in range(4))
