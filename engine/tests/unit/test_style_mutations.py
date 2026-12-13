"""S6b: the mutation spec loads, covers every rule, template and scan-chart code, and its charts break.

Running the lint side here proves the spec is executable; S6c owns the harness and the scan-chart side.
"""

import pytest

from t2.style import bins, mine, mutations, rules
from t2.style.features import _read


@pytest.fixture(scope="module")
def spec():
    return mutations.load_spec()


@pytest.fixture(scope="module")
def rule_set():
    return rules.load_rules()


@pytest.fixture(scope="module")
def templates(rule_set):
    return rules.load_templates(rules=rule_set, dimensions=bins.load_bins()["dimensions"])


def test_spec_covers_every_rule_template_and_scan_code(spec, rule_set, templates):
    assert mutations.validate_spec(spec, rule_set, templates) == []
    catching = {r["id"] for r in rule_set.rules if r["severity"] in ("error", "warning")}
    assert {e["rule"] for e in spec["published"]} == catching
    assert set(spec["templates"]) == {t["id"] for t in templates if t["kind"] == "rule"}


def test_validation_reports_a_missing_mutation(spec, rule_set, templates):
    broken = {**spec, "published": spec["published"][1:], "templates": {}}
    errs = mutations.validate_spec(broken, rule_set, templates)
    assert any(spec["published"][0]["rule"] in e for e in errs)
    assert any("template grid_by_difficulty: no recipe" in e for e in errs)


def _violations(folder, fmt, check, part, diff):
    chart, _ = _read(folder, fmt)
    got = mine.count_chart(chart, [check], None).get(f"{check.key}|{part}|{diff}")
    return 0 if got is None else got[0] - got[1]


def _check_of(rule):
    return mine.Check(
        rule["id"],
        rule["scope"],
        tuple(rule["instrument"]),
        tuple(rule["difficulty"]),
        rule.get("applies_when"),
        rule["check"],
        dict(rule.get("params") or {}),
    )


@pytest.mark.parametrize("i", range(len(mutations.load_spec()["published"])))
def test_every_published_rule_catches_its_mutation(i, spec, rule_set, tmp_path):
    entry = spec["published"][i]
    rule = rule_set.by_id()[entry["rule"]]
    fmt = entry.get("format", "chart")
    part, diff = entry["part"], entry.get("difficulty", "none")
    check = _check_of(rule)
    base = mutations.materialise(entry, "base", tmp_path / "base", spec=spec)
    bad = mutations.materialise(entry, "mutated", tmp_path / "bad", spec=spec)
    assert _violations(base, fmt, check, part, diff) == 0, f"{rule['id']} fails its clean base"
    assert _violations(bad, fmt, check, part, diff) >= 1, f"{rule['id']} misses its mutation"


def _template_cases():
    out = []
    for c in mine.all_checks():
        if not c.template:
            continue
        parts = [c.instruments[0]] + (["drums"] if "drums" in c.instruments[1:] else [])
        out += [(c.key, p, c.difficulties[0]) for p in parts]
    return out


@pytest.mark.parametrize(("key", "part", "diff"), _template_cases())
def test_every_template_combination_catches_its_mutation(key, part, diff, spec, tmp_path):
    check = next(c for c in mine.all_checks() if c.key == key)
    record = {"id": "mined.x.y.z", "template": check.template, "check": check.check}
    if check.applies_when:
        record["applies_when"] = check.applies_when
    combo = mutations.combo_of(record)
    assert combo == check.combo
    entry = mutations.entry_for(record, spec)
    kw = {"part": part, "difficulty": diff, "combo": combo, "spec": spec}
    base = mutations.materialise(entry, "base", tmp_path / "base", **kw)
    bad = mutations.materialise(entry, "mutated", tmp_path / "bad", **kw)
    assert _violations(base, "chart", check, part, diff) == 0, f"{key} {part} fails its clean base"
    assert _violations(bad, "chart", check, part, diff) >= 1, f"{key} {part} misses its mutation"


def test_scan_entries_render(spec, tmp_path):
    for e in spec["scan"]:
        for which in ("base", "mutated"):
            folder = mutations.materialise(e, which, tmp_path / e["id"] / which, spec=spec)
            chart, _ = _read(folder, "chart")
            assert chart.format == "chart"
