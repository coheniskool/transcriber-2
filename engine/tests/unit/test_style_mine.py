"""S4b: the mining engine. Synthetic counts for the section 4 bands, hand-built charts for the counting."""

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from t2 import config
from t2.charts import scan
from t2.charts.chart_reader import read_chart_file
from t2.gate.config import GATE_VERSION
from t2.style import bins, contexts, mine, rules
from t2.style.compiled import compile_expr

RES = 192


def stat(opps: int, ok: int, charts: int, charts_ok: int) -> mine.Stat:
    return mine.Stat(opps, ok, charts, charts_ok)


def both(s: mine.Stat) -> dict[str, mine.Stat]:
    return {"rock_band": s, "guitar_hero": s}


# ── Classification (AC-S14) ─────────────────────────────────────────────────────


def test_full_compliance_is_a_rule_and_ninety_percent_a_guideline():
    s = stat(1000, 1000, 100, 100)
    assert mine.classify(s, both(s), {})["level"] == "rule"
    s = stat(1000, 900, 100, 90)
    assert mine.classify(s, both(s), {})["level"] == "guideline"


def test_97_percent_on_30_opportunities_is_not_a_rule():
    s = stat(30, 29, 30, 29)
    assert mine.classify(s, both(s), {})["level"] == "insufficient data"


def test_one_lineage_only_is_a_convention():
    good, bad = stat(500, 500, 50, 50), stat(500, 100, 50, 0)
    got = mine.classify(stat(1000, 600, 100, 50), {"rock_band": good, "guitar_hero": bad}, {})
    assert (got["level"], got["lineage"]) == ("rule", "rock_band")


def test_a_rule_needs_both_lineages_and_every_large_era():
    s = stat(1000, 1000, 100, 100)
    none = mine.classify(
        s, {"rock_band": stat(20, 20, 2, 2), "guitar_hero": stat(20, 20, 2, 2)}, {}
    )
    assert none["level"] == "insufficient data"
    eras = {"rb3": stat(400, 300, 40, 30), "rb1": stat(5, 0, 2, 0)}
    assert mine.classify(s, both(s), eras)["level"] == "guideline"
    assert mine.classify(s, both(s), {"rb1": stat(5, 0, 2, 0)})["level"] == "rule"


@pytest.mark.parametrize(("charts", "level"), [(29, "insufficient data"), (30, "rule")])
def test_a_level_needs_30_charts(charts, level):
    # P2: the opportunities alone would make a rule
    s = stat(1000, 1000, charts, charts)
    assert mine.classify(s, both(s), {})["level"] == level


def test_a_convention_needs_30_charts_of_its_own_lineage():
    good, bad = stat(500, 500, 29, 29), stat(500, 100, 50, 0)
    got = mine.classify(stat(1000, 600, 79, 29), {"rock_band": good, "guitar_hero": bad}, {})
    assert (got["level"], got["lineage"]) == ("insufficient data", "rock_band")


def test_wilson_interval():
    lo, hi = mine.wilson(29, 30)
    assert 0.82 < lo < 0.84 and 0.99 < hi <= 1.0


def synthetic_records(n: int, fail_every: int) -> list[tuple[dict, dict]]:
    """`n` songs per lineage, 20 opportunities each; every `fail_every`-th chart breaks one (0: none)."""
    out = []
    for charter in ("harmonix", "neversoft"):
        for i in range(n):
            song = {"alias": f"{charter[:1]}{i:03d}", "tier": 1, "charter": charter, "icon": ""}
            ok = 19 if fail_every and i % fail_every == 0 else 20
            out.append((song, {"k|guitar|hard": [20, ok, 1.0, None if ok == 20 else 2.0]}))
    return out


@pytest.mark.parametrize(("fail_every", "level"), [(0, "rule"), (10, "guideline"), (2, "prior")])
def test_synthetic_feature_set_classifies(fail_every, level):
    strata = bins.load_bins()["strata"]
    got = mine.aggregate(synthetic_records(60, fail_every), strata)["k|guitar|hard"]
    assert got["level"] == level
    assert got["tiers"]["tier1"]["opportunities"] == 2400
    assert len(got["examples"]["pass"]) == mine.N_EXAMPLES


def test_aggregate_does_not_depend_on_input_order():
    strata = bins.load_bins()["strata"]
    recs = synthetic_records(40, 7)
    a = mine.aggregate(recs, strata)
    b = mine.aggregate(recs[::-1], strata)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_feature_threshold_respects_the_gate():
    templates = rules.load_templates()
    rows = pd.DataFrame(
        [
            {
                "alias": "a",
                "part": "guitar",
                "difficulty": "hard",
                "red_lower_in_upper_share": 0.96,
            },
            {"alias": "a", "part": "drums", "difficulty": "hard", "red_lower_in_upper_share": 1.0},
        ]
    )
    got = mine.feature_counts(rows, templates, {"a": {"gate_ok": ["guitar"]}})["a"]
    assert got["reduction_subset[value=0.95]|guitar|hard"][:2] == [1, 1]
    assert got["reduction_subset[value=0.99]|guitar|hard"][:2] == [1, 0]
    assert not [k for k in got if "|drums|" in k]


# ── Input (AC-S11, AC-S13) ──────────────────────────────────────────────────────


def song(i: int, artist: str = "", split: str = "train", **kw) -> dict:
    return {"id": f"s{i}", "song_key": f"k{i}", "artist_parts": [artist or f"a{i}"], "split": split,
            "version_ids": [f"s{i}"], "tier": 1, "charter": "harmonix", "icon": "rb1", **kw}  # fmt: skip


def gate_of(songs: list[dict], status: str = "screened") -> dict:
    return {s["id"]: {"guitar": {"status": status, "fails": ""}} for s in songs}


def test_mining_input_keeps_gated_train_songs_and_lists_rejects():
    gold = [song(1), song(2), song(3, split="test")]
    gate = gate_of(gold)
    gate["s2"]["guitar"] = {"status": "rejected", "fails": "drift"}
    songs, rejected = mine.mining_input(gold, gate, cap=10)
    assert [s["id"] for s in songs] == ["s1"]
    assert songs[0]["gate_ok"] == ["guitar"]
    assert [r["fails"] for r in rejected] == ["drift"]
    assert mine.check_mining_input(songs, 10) == []


def test_mining_input_fails_on_the_cap_a_leak_or_a_missing_gate_row():
    over = [song(i, "same") for i in range(11)]
    with pytest.raises(ValueError, match="AC-S11"):
        mine.mining_input(over, gate_of(over), cap=10)
    leak = [song(1), song(2, split="test", version_ids=["s2", "s1"])]
    with pytest.raises(ValueError, match="AC-S11"):
        mine.mining_input(leak, gate_of(leak), cap=10)
    with pytest.raises(ValueError, match="AC-S13"):
        mine.mining_input([song(1)], {}, cap=10)


@pytest.mark.skipif(
    not (config.data_root() / "style" / "gold-set.json").exists(),
    reason="no gold set on this machine",
)
def test_ac_s11_on_the_real_mining_input():
    gold = json.loads((config.data_root() / "style" / "gold-set.json").read_text(encoding="utf-8"))
    songs, _ = mine.mining_input(gold, gate_of(gold), cap=10)
    assert len(songs) > 1000
    assert {s["split"] for s in songs} == {"train"}
    assert mine.check_mining_input(songs, 10) == []


# ── Compiled checks ─────────────────────────────────────────────────────────────


def test_compiled_checks_agree_with_the_evaluator_on_every_published_example():
    n = 0
    for rule in rules.load_rules().rules:
        for ex in rule["examples"]:
            if ex["kind"] != "synthetic":
                continue
            params = rule.get("params") or {}
            ctx = {k: float("inf") if v == "inf" else v for k, v in ex["context"].items()}
            when = rule.get("applies_when")
            if when and not compile_expr(when, params)(ctx):
                got = "skip"
            else:
                got = "pass" if compile_expr(rule["check"], params)(ctx) else "fail"
            assert got == ex["expect"], rule["id"]
            n += 1
    assert n > 100


def test_checks_cover_templates_and_skip_mirrored_lane_pairs():
    keys = [c.key for c in mine.all_checks()]
    assert len(keys) == len(set(keys))
    assert "chord_shape_by_difficulty[a=G,b=O]" in keys
    assert "chord_shape_by_difficulty[a=Y,b=R]" not in keys


# ── Counting on a hand-built chart ──────────────────────────────────────────────


def chart_text(tracks: dict[str, list[str]]) -> str:
    out = [
        f"[Song]\n{{\n  Resolution = {RES}\n}}",
        "[SyncTrack]\n{\n  0 = TS 4\n  0 = B 120000\n}",
        '[Events]\n{\n  0 = E "section Intro"\n}',
    ]
    out += [f"[{n}]\n{{\n  " + "\n  ".join(body) + "\n}" for n, body in tracks.items()]
    return "\n".join(out)


def fret_lines(n: int = 16) -> list[str]:
    body = [f"{i * RES} = N {i % 5} 0" for i in range(n)]
    body += [f"{n * RES} = N 0 {RES}", f"{n * RES} = N 4 {RES}", "0 = S 2 768"]
    return body


def drum_lines() -> list[str]:
    body = [f"{i * RES // 2} = N 2 0" for i in range(16)]
    body += [f"{i * RES // 2} = N 66 0" for i in range(16)]  # cymbals
    body += ["0 = N 0 0", "96 = N 0 0", "96 = N 32 0", "0 = S 64 768", "768 = S 2 768"]
    return body


@pytest.fixture
def chart(tmp_path):
    tracks = {f"{d}Single": fret_lines() for d in ("Expert", "Hard", "Medium", "Easy")}
    tracks["ExpertDoubleBass"] = fret_lines()
    tracks["ExpertKeyboard"] = fret_lines()
    tracks["HardDrums"] = drum_lines()
    tracks["ExpertDrums"] = drum_lines()
    p = tmp_path / "notes.chart"
    p.write_text(chart_text(tracks), encoding="utf-8")
    return read_chart_file(p)


def test_every_check_finds_its_names_and_counts_violations(chart):
    got = mine.count_chart(chart, mine.all_checks(), None)  # a missing name would raise RuleError
    assert got["pub.gb.hard.no_green_orange_chord|guitar|hard"][:2] == [17, 16]
    assert got["pub.drums.lower.no_double_kick|drums|hard"][:2] == [16, 15]
    assert got["drum_close_hands_window[window_ms=20]|drums|expert"][:2] == [16, 16]
    assert got["pub.song.has_sections|song|none"][:2] == [1, 1]


def test_gate_verdicts_limit_the_parts_counted(chart):
    got = mine.count_chart(chart, mine.all_checks(), {"drums"})
    assert {k.split("|")[1] for k in got} == {"drums", "song"}


def test_onset_contexts_on_a_drum_track(chart):
    onsets = [c for _, c in contexts.contexts(chart)["drums", "hard", "onset"]]
    assert onsets[0]["lanes"] == {"K", "Yc"} and onsets[0]["has_cymbal"]
    assert onsets[1]["double_kick"] and onsets[1]["kicks_in_measure"] == 2
    assert onsets[1]["between_timekeeping"] is False  # it sits on a cymbal, not between two
    assert onsets[3]["cymbal_eighth_run"] == 4


def test_steady_gaps_and_measure_positions():
    assert contexts.steady_gaps([0, 96, 192, 960], RES) == [(0, 96), (96, 192)]
    assert contexts.measure_pos(768 + 288, [(0, 768), (768, 576)]) == 1.5


# ── End to end ──────────────────────────────────────────────────────────────────


def test_run_mine_writes_identical_valid_outputs_on_rerun(tmp_path):
    folder = tmp_path / "song"
    folder.mkdir()
    (folder / "notes.chart").write_text(
        chart_text({"ExpertSingle": fret_lines(), "HardSingle": fret_lines()}), encoding="utf-8"
    )
    gold, index, gate = [], [], ["id,instrument,status,fails,gate_version"]
    for i, charter in enumerate(["harmonix", "neversoft"] * 3):
        gold.append(song(i, charter=charter))
        index.append({"id": f"s{i}", "path": str(folder), "chart_format": "chart"})
        gate.append(f"s{i},guitar,screened,,{GATE_VERSION}")
    (tmp_path / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    pd.DataFrame(index).to_parquet(tmp_path / "index.parquet")
    (tmp_path / "gate.csv").write_text("\n".join(gate), encoding="utf-8")
    pd.DataFrame(columns=["alias", "part", "difficulty", "red_lower_in_upper_share"]).to_parquet(
        tmp_path / "features.parquet"
    )
    kw = {"gate_csv": tmp_path / "gate.csv", "gold_path": tmp_path / "gold.json", "workers": 1,
          "index_path": tmp_path / "index.parquet", "features_path": tmp_path / "features.parquet"}  # fmt: skip
    out = tmp_path / "out"
    names = ("support.json", "summary.json", "mined.yaml", "published-support.yaml")
    mine.run_mine(out=out, **kw)
    first = {n: (out / n).read_bytes() for n in names}
    mine.run_mine(out=out, **kw)  # from the cache
    assert first == {n: (out / n).read_bytes() for n in names}
    mine.run_mine(out=out, resume=False, **kw)  # recounted
    assert first == {n: (out / n).read_bytes() for n in names}

    filled = rules.load_rules(out / "published-support.yaml").by_id()
    published = rules.load_rules().by_id()
    assert {i: (r["strength"], r["status"]) for i, r in filled.items()} == {
        i: (r["strength"], r["status"]) for i, r in published.items()
    }
    assert filled["pub.gb.hard.no_green_orange_chord"]["support"]["guitar/hard"]["tiers"]
    assert yaml.safe_load((out / "mined.yaml").read_text(encoding="utf-8"))["version"] == 1


def test_mined_records_validate(tmp_path):
    check = next(
        c for c in mine.all_checks() if c.key == "chord_size_max_by_difficulty[max_size=2]"
    )
    strata = bins.load_bins()["strata"]
    recs = [
        (s, {f"{check.key}|guitar|hard": c["k|guitar|hard"]}) for s, c in synthetic_records(60, 0)
    ]
    records = mine.mined_records(mine.aggregate(recs, strata), [check])
    assert [r["strength"] for r in records] == ["mined"]
    assert rules.validate_rule(records[0], rules.load_rules().sources) == []


def test_a_lineage_convention_takes_min_compliance_from_its_own_lineage():
    check = next(
        c for c in mine.all_checks() if c.key == "chord_size_max_by_difficulty[max_size=2]"
    )
    strata = bins.load_bins()["strata"]
    recs = []
    for s, c in synthetic_records(60, 0):  # Harmonix all comply; every Neversoft chart breaks one
        n, ok, t_pass, _ = c["k|guitar|hard"]
        if s["charter"] == "neversoft":
            ok, fail = n - 1, 2.0
        else:
            fail = None
        recs.append((s, {f"{check.key}|guitar|hard": [n, ok, t_pass, fail]}))
    results = mine.aggregate(recs, strata)
    (record,) = mine.mined_records(results, [check])
    assert record["lineage"] == "rock_band"
    assert results[f"{check.key}|guitar|hard"]["tiers"]["tier1"]["chart_compliance"] == 0.5
    assert record["threshold"] == {"min_compliance": 1.0}


# ── Severities (Aaron, 2026-12-12) ──────────────────────────────────────────────


def test_five_note_chords_and_lower_double_kicks_are_warnings():
    by = rules.load_rules().by_id()
    assert by["pub.scan.fret.max_chord_four"]["severity"] == "warning"
    assert by["pub.drums.lower.no_double_kick"]["severity"] == "warning"
    assert scan.severity_of("invalidChord", "guitar", "expert") == "warning"
    assert scan.severity_of("invalidChord", "drums", "expert") == "error"
    assert scan.severity_of("difficultyForbiddenNote", "drums", "hard") == "warning"
    assert scan.severity_of("difficultyForbiddenNote", "guitar", "hard") == "error"


def test_gate_train_selection_is_train_only():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "s4b_gate.py"
    spec = importlib.util.spec_from_file_location("s4b_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gold = [song(1, tier=2), song(2), song(3, split="test"), song(4, split="val")]
    assert mod.train_ids(gold, None) == ["s2", "s1"]
    assert mod.train_ids(gold, None, tier=1) == ["s2"]
