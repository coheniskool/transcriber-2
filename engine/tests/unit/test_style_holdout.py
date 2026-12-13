"""S6a: held-out compliance and false positives, on synthetic counts and hand-written charts."""

import json

import pandas as pd
import pytest
import yaml

from t2.gate.config import GATE_VERSION
from t2.style import holdout, mine, rules

RES = 192
RULE = "pub.gb.hard.no_green_orange_chord"
MINED = "mined.chord_shape_by_difficulty.guitar_hard.a_g_b_o"


def rec(strength="mined", severity="warning") -> dict:
    return {"id": "r", "strength": strength, "severity": severity, "threshold": {}}


def support(charts: int, ok: int) -> dict:
    s = {"charts": charts, "charts_ok": ok}
    return {"k": {"tiers": {"tier1": s}, "lineages": {"rock_band": s}}}


def records(n: int, broken: int, charter: str = "harmonix") -> list:
    return [
        ({"tier": 1, "charter": charter}, {"k": [10, 9 if i < broken else 10, 0, None]})
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("rule", "train_ok", "broken", "expect"),
    [
        (rec(), 98, 2, []),  # 98 % against 98 %
        (rec(), 100, 4, ["AC-S2", "AC-S3"]),  # 96 %: 4 points down and 4 % false positives
        (rec(), 92, 3, ["AC-S2"]),  # 97 % against 92 %: further than 3 points, upwards
        (rec("guideline", "info"), 90, 10, []),  # a guideline is not a lint check
        (rec("guideline", "info"), 90, 20, ["AC-S2"]),
        (rec("published"), 50, 3, []),  # AC-S2 is for mined rules
        (rec("published"), 100, 4, ["AC-S3"]),
        (rec("published", "error"), 100, 1, ["AC-S3"]),  # an error fires on none
    ],
)
def test_verdicts(rule, train_ok, broken, expect):
    row = holdout.measure(rule, ["k"], "all", support(100, train_ok), records(100, broken))
    assert [r[:5] for r in row["reasons"]] == expect
    assert (row["test_charts"], row["false_positives"]) == (100, broken)


def test_lineage_rule_is_measured_on_its_lineage_and_no_data_is_not_a_pass():
    mixed = records(50, 0) + records(50, 50, "neversoft")
    row = holdout.measure(rec(), ["k"], "rock_band", support(100, 100), mixed)
    assert (row["verdict"], row["test_charts"]) == ("pass", 50)
    assert holdout.measure(rec(), ["k"], "all", support(100, 100), [])["verdict"] == "no test data"


def test_demotion_steps():
    for before, after in (
        (("mined", "warning"), ("guideline", "info")),
        (("guideline", "info"), ("prior", "info")),
        (("published", "error"), ("published", "warning")),
        (("published", "warning"), ("published", "info")),
    ):
        r = rec(*before)
        holdout.demote(r, ["AC-S2: why"])
        assert (r["strength"], r["severity"]) == after and "why" in r["notes"]


def song(i: int, split: str = "train", **kw) -> dict:
    return {"id": f"s{i}", "song_key": f"k{i}", "artist_parts": [f"a{i}"], "split": split,
            "version_ids": [f"s{i}"], "tier": 1, "charter": "harmonix", "icon": "rb1", **kw}  # fmt: skip


def test_held_out_excludes_locked_songs_by_id_version_and_song_key():
    gold = [song(1, "test"), song(2, "test", version_ids=["s2", "old2"]), song(3, "test"),
            song(4, "test"), song(5, "train"), song(6, "test", tier=2)]  # fmt: skip
    keep, out = holdout.held_out(gold, {"s1", "old2"}, {"k3"})
    assert [s["id"] for s in keep] == ["s4"]
    assert [(e["id"], e["matched"]) for e in out] == [
        ("s1", ["id"]),
        ("s2", ["id"]),
        ("s3", ["song_key"]),
    ]


def chart_text(green_orange: bool) -> str:
    body = [f"{i * RES} = N {i % 4} 0" for i in range(16)]
    body.append(f"{16 * RES} = N 0 0")
    body.append(f"{16 * RES} = N {4 if green_orange else 1} 0")
    notes = "\n  ".join(body)
    return (
        f"[Song]\n{{\n  Resolution = {RES}\n}}\n[SyncTrack]\n{{\n  0 = TS 4\n  0 = B 120000\n}}\n"
        f"[HardSingle]\n{{\n  {notes}\n}}"
    )


def test_a_rule_that_fails_on_test_is_demoted_with_its_reason(tmp_path):
    good, bad = tmp_path / "good", tmp_path / "bad"
    for folder, green_orange in ((good, False), (bad, True)):
        folder.mkdir()
        (folder / "notes.chart").write_text(chart_text(green_orange), encoding="utf-8")
    gold = [song(i, charter=c) for i, c in enumerate(["harmonix", "neversoft"] * 150)]
    gold += [song(1000, "test"), song(1001, "test"), song(1002, "test")]
    index = [
        {"id": s["id"], "song_key": s["song_key"], "chart_format": "chart",
         "path": str(bad if s["split"] == "test" else good)}
        for s in gold
    ]  # fmt: skip
    gate = ["id,instrument,status,fails,gate_version"]
    gate += [f"{s['id']},guitar,screened,,{GATE_VERSION}" for s in gold]
    (tmp_path / "gold.json").write_text(json.dumps(gold), encoding="utf-8")
    pd.DataFrame(index).to_parquet(tmp_path / "index.parquet")
    (tmp_path / "gate.csv").write_text("\n".join(gate), encoding="utf-8")
    pd.DataFrame(columns=["alias", "part", "difficulty", "red_lower_in_upper_share"]).to_parquet(
        tmp_path / "features.parquet"
    )
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "guitar-locked.json").write_text('{"ids": ["s1002"]}', encoding="utf-8")
    common = {"gold_path": tmp_path / "gold.json", "index_path": tmp_path / "index.parquet",
              "gate_csv": tmp_path / "gate.csv", "workers": 1}  # fmt: skip
    mine.run_mine(out=tmp_path / "mining", features_path=tmp_path / "features.parquet", **common)
    before = (tmp_path / "mining" / "mined.yaml").read_bytes()
    published = rules.PUBLISHED_PATH.read_bytes()

    out = tmp_path / "s6a"
    got = holdout.run(mining=tmp_path / "mining", out=out, locked_dir=tmp_path / "locked", **common)
    assert (got["songs"], got["locked_excluded"], got["smoke"]) == (2, 1, False)
    why = {d["rule"]: d for d in json.loads((out / "demotions.json").read_text("utf-8"))}
    assert why[MINED]["reasons"][0].startswith("AC-S2: 0.0% of 2 test charts comply, train 100.0%")
    assert why[RULE]["change"] == "severity warning -> info"
    copy = rules.load_rules(out / "mined-demoted.yaml").by_id()[MINED]
    assert (copy["strength"], copy["severity"]) == ("guideline", "info")
    assert "S6a demotion" in copy["notes"]
    assert "AC-S3" in rules.load_rules(out / "published-demoted.yaml").by_id()[RULE]["notes"]
    assert f"| {MINED} |" in (out / "table.md").read_text(encoding="utf-8")
    assert (tmp_path / "mining" / "mined.yaml").read_bytes() == before
    assert rules.PUBLISHED_PATH.read_bytes() == published
    assert yaml.safe_load(before)["rules"]

    summary = json.loads((tmp_path / "mining" / "summary.json").read_text("utf-8"))
    (tmp_path / "mining" / "summary.json").write_text(
        json.dumps({**summary, "signature": "old"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="rerun"):
        holdout.run(mining=tmp_path / "mining", out=out, locked_dir=tmp_path / "locked", **common)
