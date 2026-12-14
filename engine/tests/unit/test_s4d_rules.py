"""S4d: the committed complete rule file and the conflicts spec (scripts/s4d_rules.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

from t2.style import rules

ENGINE = Path(__file__).resolve().parents[2]
COMPLETE = ENGINE / "t2" / "charts" / "rules" / "complete.yaml"
SPEC = ENGINE / "t2" / "style" / "conflicts.yaml"
DOC = ENGINE.parent / "docs" / "chart-style-conflicts.md"


def _script():
    spec = importlib.util.spec_from_file_location("s4d_rules", ENGINE / "scripts" / "s4d_rules.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def complete() -> rules.RuleSet:
    return rules.load_rules(COMPLETE)  # validates


def test_complete_has_every_published_rule_once(complete):
    published = {r["id"] for r in rules.load_rules().rules}
    ids = [r["id"] for r in complete.rules]
    assert len(ids) == len(set(ids))
    assert published <= set(ids)
    assert any(i.startswith("mined.") for i in ids)


def test_every_rule_has_support_and_a_real_example(complete):
    for r in complete.rules:
        assert r["support"], r["id"]
        assert any(e["kind"] == "real" for e in r["examples"]), r["id"]


def test_published_strength_is_untouched(complete):
    # S4d resolves nothing: published rules keep strength and status; only S6a's severity changes apply
    base = rules.load_rules().by_id()
    for r in complete.rules:
        if r["id"] in base:
            assert r["strength"] == "published"
            assert r["status"] == base[r["id"]]["status"]
            assert r["check"] == base[r["id"]]["check"]


def test_conflicts_spec_names_real_rules_and_doc_lists_each(complete):
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    ids = set(complete.by_id())
    doc = DOC.read_text(encoding="utf-8")
    for c in spec["conflicts"]:
        assert set(c["rules"]) <= ids, c["id"]
        assert {"question", "recommendation", "short", "cells"} <= set(c), c["id"]
        assert f"## {c['id']} " in doc
        pointer = f"docs/chart-style-conflicts.md#{c['id'].lower()}"
        for rid in c["rules"]:
            assert any(x["with"] == pointer for x in complete.by_id()[rid].get("conflicts", [])), (
                rid
            )


def test_demotion_evidence_labels():
    mod = _script()
    one = {"test_charts": 23, "train": 0.915, "test": 0.957, "false_positives": 1,
           "reasons": ["AC-S2: ...", "AC-S3: ..."]}  # fmt: skip
    label, detail = mod.demotion_evidence(one)
    assert label == "weak" and "one chart" in detail
    many = {
        "test_charts": 51,
        "train": 0.54,
        "test": 0.706,
        "false_positives": 15,
        "reasons": ["AC-S3: ..."],
    }
    assert mod.demotion_evidence(many)[0] == "firm"
    shifted = {
        "test_charts": 200,
        "train": 0.99,
        "test": 0.80,
        "false_positives": 0,
        "reasons": ["AC-S2: ..."],
    }
    assert mod.demotion_evidence(shifted)[0] == "firm"


def test_no_mined_record_rests_on_fewer_than_30_charts(complete):
    mod = _script()
    for r in complete.rules:
        if r["id"].startswith("mined."):
            assert mod.backing_charts(r["lineage"], r["support"]) >= 30, r["id"]
        else:
            for key, cell in r["support"].items():
                if mod.backing_charts(cell["lineage"], cell) < 30:
                    assert cell["level"] == "insufficient data", (r["id"], key)


def test_checkpoint_25_answers_are_applied(complete):
    spec = yaml.safe_load(SPEC.read_text(encoding="utf-8"))
    assert all(c["answer"] and c["applied"] for c in spec["conflicts"])
    by = complete.by_id()
    severity = {
        "pub.scan.fret.medium_no_orange": "warning",  # C01
        "pub.scan.fret.easy_no_orange_blue": "warning",
        "pub.gb.all.lane_consistency": "info",
        "pub.gb.hard.lane_consistency": "warning",
        "pub.gb.all.sustain_gap_32nd": "warning",  # C02, C07
        "pub.gb.medium.sustain_gap_quarter": "info",
        "pub.gb.expert.sustain_min_length": "info",  # C03
        "pub.drums.easy.no_kick_with_hands": "warning",  # C05
        "pub.drums.all.sp_not_touching_fill": "warning",  # C06
        "pub.scan.fret.bad_sustain_gap": "warning",  # C07
        "pub.gb.all.sustain_gap_16th": "info",
        "pub.gb.all.no_overlap": "warning",  # C08
        "pub.gb.medium_easy.no_forced_hopo": "warning",  # C09
        "pub.gb.hard.no_chord_to_chord_hopo": "warning",
        "pub.keys.all.sustained_chord_gap": "info",  # C10
        "pub.gb.easy.no_chords": "warning",  # C11
        "pub.gb.all.quantized": "info",  # C12
        "pub.vocals.phrase_capital": "info",  # C13
    }
    assert {i: by[i]["severity"] for i in severity} == severity
    assert by["pub.gb.all.lane_consistency"]["difficulty"] == ["medium", "easy"]
    assert by["pub.gb.hard.lane_consistency"]["difficulty"] == ["hard"]
    assert set(by["pub.gb.hard.lane_consistency"]["support"]) == {"guitar/hard", "bass/hard"}
    assert "keys" not in by["pub.scan.fret.medium_no_orange"]["instrument"]  # C10
    assert by["pub.vocals.phrase_capital"]["instrument"] == ["vocals", "harm1"]
