"""T19: `t2 lint`, and S6's mutation tests run through it."""

import json
import shutil

import pytest

from t2 import cli
from t2.charts import lint, scan
from t2.style import mine, mutations, rules

SPEC = mutations.load_spec()
COMPLETE = rules.load_rules(rules.PUBLISHED_PATH.with_name("complete.yaml"))
MINED = [r for r in COMPLETE.rules if r["id"].startswith("mined.")]
# C01 (b): complete.yaml takes keys off `pub.scan.fret.easy_no_orange_blue` (mutated on keys in published.yaml),
# and splits `pub.gb.all.lane_consistency` (now medium and easy) from the new Hard rule,
# so published.yaml's one mutation entry (on Hard) is run once per half
_ALL = next(e for e in SPEC["published"] if e["rule"] == "pub.gb.all.lane_consistency")
_EASY = next(e for e in SPEC["published"] if e["rule"] == "pub.scan.fret.easy_no_orange_blue")
PUBLISHED = [
    *(e for e in SPEC["published"] if e is not _ALL and e is not _EASY),
    {**_EASY, "part": "guitar"},
    {**_ALL, "difficulty": "medium"},
    {**_ALL, "rule": "pub.gb.hard.lane_consistency", "difficulty": "hard"},
]


@pytest.fixture(autouse=True)
def rules_once(monkeypatch):
    """`t2 lint` loads complete.yaml (about 5 s) once per call; hand it the copy loaded above."""
    load = rules.load_rules
    monkeypatch.setattr(
        rules,
        "load_rules",
        lambda *a, **k: COMPLETE if a and a[0].name == "complete.yaml" else load(*a, **k),
    )


def t2_lint(folder, capsys):
    code = cli.main(["lint", str(folder)])
    assert code in (0, 1)
    capsys.readouterr()
    return json.loads(lint.report_paths(folder)[0].read_text("utf-8"))["lint"]


def failures(result, rule, part, diff):
    return sum(
        r["failures"]
        for r in result["failing_rules"]
        if (r["rule"], r["part"], r["difficulty"]) == (rule, part, diff)
    )


@pytest.fixture
def no_scan(monkeypatch):
    def fail(folder):
        raise scan.ScanError("not installed")

    monkeypatch.setattr(scan, "scan_chart_folder", fail)


def test_every_catching_published_rule_has_a_mutation():
    catching = {
        r["id"] for r in rules.load_rules().rules if r["severity"] in mutations.CATCHING
    } | {r["id"] for r in COMPLETE.rules if r["id"].startswith("pub.") and r["severity"] != "info"}
    assert catching <= {e["rule"] for e in PUBLISHED}


@pytest.mark.parametrize("entry", PUBLISHED, ids=lambda e: e["rule"])
def test_published_mutation_through_t2_lint(entry, tmp_path, capsys, no_scan):
    part, diff = entry["part"], entry.get("difficulty", "none")
    got = {}
    for which in ("base", "mutated"):
        folder = mutations.materialise(entry, which, tmp_path / which, spec=SPEC)
        got[which] = failures(t2_lint(folder, capsys), entry["rule"], part, diff)
    assert got["base"] == 0 and got["mutated"] >= 1


def test_every_mined_rule_mutation_through_lint(tmp_path, no_scan):
    missed = []
    checks = mine.all_checks()  # once: `combo_of` would reload the rule files per record
    for r in MINED:
        entry = mutations.entry_for(r, SPEC)
        combo = mutations.combo_of(r, checks)
        one = rules.RuleSet(**{**vars(COMPLETE), "rules": [r]})
        for part, diff in ((p, d) for p in r["instrument"] for d in r["difficulty"]):
            kw = {"part": part, "difficulty": diff, "combo": combo, "spec": SPEC}
            got = []
            for which in ("base", "mutated"):
                folder = mutations.materialise(entry, which, tmp_path / which, **kw)
                result = lint.lint_folder(folder, rule_set=one)
                got.append(failures(result, r["id"], part, diff))
            if got[0] or not got[1]:
                missed.append(f"{r['id']} {part}/{diff}: {got}")
    assert not missed


@pytest.mark.skipif(
    not (scan.TOOLS_DIR / "node_modules" / "scan-chart").is_dir() or not shutil.which("node"),
    reason="scan-chart not installed",
)
def test_scan_mutations_through_t2_lint(tmp_path, capsys):
    missed = []
    for e in (x for x in [*SPEC["published"], *SPEC["scan"]] if x.get("scan")):
        codes = {}
        for which in ("base", "mutated"):
            folder = mutations.materialise(e, which, tmp_path / which, spec=SPEC)
            codes[which] = set(t2_lint(folder, capsys)["scan"]["by_code"])
        missed += [c for c in e["scan"] if c in codes["base"] or c not in codes["mutated"]]
    assert not missed


def test_report_keeps_other_keys_leaves_folder_alone_and_isolates_scan(tmp_path, capsys, no_scan):
    entry = SPEC["published"][0]
    folder = mutations.materialise(entry, "mutated", tmp_path / "song", spec=SPEC)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    json_path, md_path = lint.report_paths(folder)
    json_path.write_text('{"keep": 1}', "utf-8")
    assert cli.main(["lint", str(folder)]) == 1
    report = json.loads(json_path.read_text("utf-8"))
    assert report["keep"] == 1 and report["lint"]["errors"][0].startswith("scan: ScanError")
    assert report["lint"]["failing_rules"]
    assert "not run" in md_path.read_text("utf-8")
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_broken_chart_and_missing_chart(tmp_path, no_scan):
    (tmp_path / "notes.mid").write_bytes(b"not a midi file")
    assert lint.lint_folder(tmp_path)["errors"][0].startswith("rules: ")
    assert cli.main(["lint", str(tmp_path / "nowhere")]) == 2
