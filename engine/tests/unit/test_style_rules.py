"""S4a: rule schema and validator, the published-rule catalogue, mining templates and conditioning bins."""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import pytest
import yaml

from t2.style import bins as B
from t2.style import rules as R

REPO = Path(__file__).resolve().parents[3]
RULES = R.load_rules()
BINS = B.load_bins()


def minimal_rule(**kw):
    rule = {
        "id": "pub.test.expert.no_wide",
        "statement": "A test rule for the schema.",
        "instrument": ["guitar"],
        "difficulty": ["expert"],
        "scope": "onset",
        "check": 'not (has("G") and has("O"))',
        "threshold": {"max_violations": 0},
        "severity": "warning",
        "strength": "published",
        "status": "settled",
        "source": [{"ref": "c3_gb", "quote": "Some exact passage from the source."}],
        "support": None,
        "examples": [
            {"kind": "synthetic", "expect": "pass", "context": {"lanes": ["G", "Y"]}},
            {"kind": "synthetic", "expect": "fail", "context": {"lanes": ["G", "O"]}},
        ],
    }
    rule.update(kw)
    return rule


# ---------------------------------------------------------------- the published catalogue


def test_published_yaml_loads_and_validates():
    assert len(RULES.rules) >= 50
    assert R.validate_file(yaml.safe_load(RULES.path.read_text(encoding="utf-8"))) == []


def test_every_entry_cites_a_source_passage():
    for item in RULES.rules + RULES.format_facts + RULES.strum_claims:
        assert item["source"], item["id"]
        for s in item["source"]:
            assert s["ref"] in RULES.sources, (item["id"], s["ref"])
            assert len(s["quote"]) >= 10, item["id"]
    for key, src in RULES.sources.items():
        assert src["url"].startswith("http"), key
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", src["accessed"]), key


def test_published_rules_are_published_and_never_cite_mined():
    for r in RULES.rules:
        assert r["strength"] == "published" and r["id"].startswith("pub."), r["id"]
        assert all(s["ref"] != "mined" for s in r["source"]), r["id"]
        assert r["support"] is None, r["id"]  # S4b fills support


def test_unclear_rules_say_why_and_are_not_errors():
    unclear = [r for r in RULES.rules if r["status"] == "unclear"]
    assert unclear, "the docs leave several rules open; they must be marked"
    for r in unclear:
        assert len(r["unclear_reason"]) > 20, r["id"]
        assert r["severity"] != "error", r["id"]


def test_each_published_rule_accepts_and_rejects_its_synthetic_cases():
    for r in RULES.rules:
        outcomes = {
            R.outcome(r, ex["context"]) for ex in r["examples"] if ex["kind"] == "synthetic"
        }
        assert {"pass", "fail"} <= outcomes, r["id"]


def test_catalogue_covers_instruments_and_difficulties():
    covered = {(p, d) for r in RULES.rules for p in r["instrument"] for d in r["difficulty"]}
    for part in ("guitar", "bass", "keys", "drums"):
        for diff in ("expert", "hard", "medium", "easy"):
            assert (part, diff) in covered, (part, diff)
    assert ("vocals", "none") in covered and ("song", "none") in covered


def test_known_rules_present_with_their_numbers():
    by = RULES.by_id()
    assert by["pub.gb.all.sustain_gap_32nd"]["params"]["min_gap_beats"] == 0.125  # 1/32 note
    assert by["pub.scan.fret.bad_sustain_gap"]["params"]["min_gap_ms"] == 40
    assert by["pub.drums.all.max_two_hands"]["severity"] == "error"
    # sources disagree: both sides are recorded, the scan-chart side is unclear
    assert by["pub.scan.fret.medium_no_orange"]["status"] == "unclear"
    assert {c["with"] for c in by["pub.gb.all.lane_consistency"]["conflicts"]} >= {
        "pub.scan.fret.medium_no_orange"
    }


def test_strum_claims_quote_the_vendored_code():
    files = {c["file"] for c in RULES.strum_claims}
    assert "vendor/strum/src/inference/c3_rules.py" in files
    assert "vendor/strum/scripts/chart_postprocess.py" in files
    for c in RULES.strum_claims:
        text = (REPO / c["file"]).read_text(encoding="utf-8")
        assert " ".join(c["claim"].split()) in " ".join(text.split()), c["id"]
        assert c["verdict"] in R.VERDICTS
    assert {c["verdict"] for c in RULES.strum_claims} >= {"agrees", "differs", "unsupported"}


def test_for_part_selects_by_instrument_and_difficulty():
    ids = {r["id"] for r in RULES.for_part("guitar", "medium")}
    assert "pub.gb.medium.no_wide_chords" in ids
    assert "pub.gb.easy.no_chords" not in ids
    assert all("drums" in r["instrument"] for r in RULES.for_part("drums", "easy"))


# ---------------------------------------------------------------- schema and validator


def test_minimal_rule_is_valid():
    assert R.validate_rule(minimal_rule(), RULES.sources) == []


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"severity": "fatal"}, "fatal"),
        ({"scope": "bar"}, "bar"),
        ({"difficulty": ["insane"]}, "insane"),
        ({"threshold": {}}, "threshold"),
        ({"id": "rule.one"}, "does not match"),
        ({"check": "chord_sizee <= 2"}, "unknown name 'chord_sizee'"),
        ({"check": "lanes.count('G') < 2"}, "Attribute not allowed"),
        ({"check": "__import__('os')"}, "not allowed"),
        ({"check": "(lambda: 1)()"}, "not allowed"),
        ({"check": "lanes[0] == 'G'"}, "Subscript not allowed"),
        ({"check": "chord_size <="}, "syntax error"),
        ({"status": "unclear"}, "needs unclear_reason"),
        ({"unclear_reason": "a reason that is long enough"}, "settled rule"),
        ({"strength": "mined"}, "id prefix"),
        ({"source": [{"ref": "c3_gb"}]}, "no quote"),
        ({"source": [{"ref": "nowhere", "quote": "Some exact passage here."}]}, "registry"),
        ({"source": [{"ref": "mined"}]}, "cannot cite 'mined'"),
        ({"scope": "song", "check": "n_sections > 0"}, "scope song"),
        ({"examples": []}, "synthetic pass and a synthetic fail"),
    ],
)
def test_validator_rejects(change, needle):
    errs = R.validate_rule(minimal_rule(**change), RULES.sources)
    assert any(needle in e for e in errs), errs


def test_validator_rejects_missing_field():
    rule = minimal_rule()
    del rule["source"]
    assert any("source" in e for e in R.validate_rule(rule, RULES.sources))


def test_validator_evaluates_synthetic_examples():
    wrong = minimal_rule()
    wrong["examples"][1]["context"] = {"lanes": ["G", "Y"]}  # labelled fail, actually passes
    assert any("expected fail" in e for e in R.validate_rule(wrong, RULES.sources))
    incomplete = minimal_rule(check="chord_size <= 2")
    assert any("no value for 'chord_size'" in e for e in R.validate_rule(incomplete, RULES.sources))
    no_lanes = minimal_rule()
    no_lanes["examples"][0]["context"] = {}
    assert any("no value for 'lanes'" in e for e in R.validate_rule(no_lanes, RULES.sources))


def test_validate_file_finds_duplicates_and_bad_links():
    data = yaml.safe_load(RULES.path.read_text(encoding="utf-8"))
    bad = copy.deepcopy(data)
    bad["rules"].append(copy.deepcopy(bad["rules"][0]))
    assert any("duplicate id" in e for e in R.validate_file(bad))
    bad = copy.deepcopy(data)
    bad["strum_claims"][0]["rules"] = ["pub.no.such.rule"]
    assert any("unknown rule" in e for e in R.validate_file(bad))
    with pytest.raises(R.RuleError):
        R.load_rules(_write(bad))


def _write(data) -> Path:
    import tempfile

    p = Path(tempfile.mkdtemp()) / "rules.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_evaluate_semantics():
    ctx = {"lanes": ["G", "O"], "prev_lanes": ["Y"], "x": 2, "song_bpm": 90, "inf_val": math.inf}
    assert R.evaluate('has("G") and count("G", "R", "O") == 2', ctx)
    assert R.evaluate('prev_has("Y") and not prev_has("G")', ctx)
    assert R.evaluate("1 < x <= 2", ctx) and not R.evaluate("1 < x < 2", ctx)
    assert R.evaluate("(0.75 if song_bpm > 100 else 0.5) == 0.5", ctx)
    assert R.evaluate("inf_val > 1e9", ctx)
    assert R.evaluate('upper_first("Hel-") and not upper_first("hel-")', ctx)
    assert R.evaluate("subset(prev_lanes, lanes)", {"lanes": ["G"], "prev_lanes": []})
    assert R.evaluate("x >= lim", ctx, {"lim": 2})


def test_lane_functions_need_a_lane_scope():
    assert R.check_expression('has("G")', "phrase") != []
    assert R.check_expression('has("G")', "onset") == []


# ---------------------------------------------------------------- templates and bins


def test_templates_load_and_link():
    templates = R.load_templates(rules=RULES, dimensions=BINS["dimensions"])
    ids = {t["id"] for t in templates}
    assert {r["template"] for r in RULES.rules if "template" in r} <= ids
    sections = {t["spec"].split()[0] for t in templates}
    assert {"3.1", "3.2", "3.3", "3.4", "3.5", "3.6"} <= sections
    claimed = {c for t in templates for c in t.get("strum_claims", [])}
    assert {"strum.pp_min_gap", "strum.pp_single_tom", "strum.pp_close_hands"} <= claimed


def test_templates_never_mine_contour_agreement():
    data = yaml.safe_load(R.TEMPLATES_PATH.read_text(encoding="utf-8"))
    assert "aud_contour_agreement" in {d["feature"] for d in data["do_not_mine"]}
    bad = copy.deepcopy(data)
    bad["templates"][0]["features"] = ["aud_contour_agreement"]
    assert any("do_not_mine" in e for e in R.validate_templates(bad, RULES))


def test_template_sweeps_are_checked():
    data = yaml.safe_load(R.TEMPLATES_PATH.read_text(encoding="utf-8"))
    bad = copy.deepcopy(data)
    t = next(t for t in bad["templates"] if t["kind"] == "rule")
    t["expression"] = "chord_sizee <= {max_size}"
    t["sweep"] = {"max_size": [1]}
    assert any("unknown name" in e for e in R.validate_templates(bad, RULES))
    t["expression"] = "chord_size <= {missing}"
    assert any("not in sweep" in e for e in R.validate_templates(bad, RULES))


def test_bins_written_down():
    dims = BINS["dimensions"]
    assert set(B.DIMENSIONS) <= set(dims)
    assert BINS["min_songs"] >= 1 and BINS["fallback"] == "pooled_tier1"
    for d in B.DIMENSIONS:
        assert dims[d]["measure"].strip()
    assert dims["stem_activity"]["status"] == "provisional"


@pytest.mark.parametrize(
    ("bpm", "label"),
    [(None, "unknown"), (float("nan"), "unknown"), (80, "lt100"), (100, "100_120"), (139.9, "120_140"),
     (160, "ge160"), (250, "ge160")],
)  # fmt: skip
def test_tempo_bin(bpm, label):
    assert B.tempo_bin(bpm, BINS) == label


@pytest.mark.parametrize(
    ("genre", "family"),
    [("Pop Punk", "punk_emo"), ("Nu-Metal", "metal"), ("pop-rock", "pop_dance_urban"), ("Classic Rock", "rock"),
     ("blues rock", "country_blues_folk"), ("Indie Rock", "alternative"), ("Prog", "prog_psych"),
     ("", "other"), (None, "other"), ("Novelty", "other")],
)  # fmt: skip
def test_genre_family(genre, family):
    assert B.genre_family(genre, BINS) == family


def test_activity_and_energy_bins():
    assert B.activity_bin(None, BINS) == "unknown"
    assert B.activity_bin(0.1, BINS) == "sparse"
    assert B.activity_bin(0.5, BINS) == "partial"
    assert B.activity_bin(0.9, BINS) == "full"
    assert B.energy_bin(-10.0, BINS) == "quiet" and B.energy_bin(5.0, BINS) == "loud"


def test_bins_validator_catches_problems():
    bad = copy.deepcopy(BINS)
    bad["dimensions"]["tempo"]["edges"] = [140, 100]
    assert any("increasing" in e for e in B.validate_bins(bad))
    bad = copy.deepcopy(BINS)
    bad["dimensions"]["tempo"]["anchors"].pop("100")
    assert any("anchor" in e for e in B.validate_bins(bad))
    bad = copy.deepcopy(BINS)
    del bad["dimensions"]["genre"]
    assert any("missing dimensions" in e for e in B.validate_bins(bad))
    bad = copy.deepcopy(BINS)
    bad["dimensions"]["genre"]["order"].pop()
    assert any("order" in e for e in B.validate_bins(bad))
