"""R7: scan-chart wrapper. Severity mapping is pure; the Node tests skip when scan-chart is not installed."""

import shutil

import pytest

from t2.charts import scan

HAVE_SCAN = bool(shutil.which("node")) and (scan.TOOLS_DIR / "node_modules" / "scan-chart").is_dir()

CHART_OK = """[Song]
{
  Name = "Synthetic"
  Resolution = 192
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
}
[Events]
{
  0 = E "section Intro"
}
[ExpertSingle]
{
  768 = N 0 0
  960 = N 1 0
  1152 = N 2 0
  1344 = N 3 0
  1536 = S 2 192
  1536 = N 4 0
}
"""

# Easy track has a chord (3 notes) which Easy forbids; no Expert; no sync track tempo
CHART_BROKEN = """[Song]
{
  Name = "Broken"
  Resolution = 192
}
[SyncTrack]
{
  0 = TS 4
  0 = B 120000
}
[Events]
{
}
[EasySingle]
{
  768 = N 0 0
  768 = N 1 0
  768 = N 2 0
  960 = N 3 0
}
"""


def test_every_mapped_severity_is_valid():
    assert set(scan.SEVERITY.values()) <= set(scan.SEVERITIES)


def test_known_codes():
    assert scan.severity_of("brokenNote") == "error"
    assert scan.severity_of("noStarPower") == "info"
    assert scan.severity_of("badSustainGap") == "warning"


def test_unknown_code_is_a_warning_not_dropped():
    assert scan.severity_of("someFutureCode") == "warning"


def test_missing_node_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(scan.shutil, "which", lambda _n: None)
    monkeypatch.setattr(scan, "TOOLS_DIR", tmp_path)
    (tmp_path / "node_modules" / "scan-chart").mkdir(parents=True)
    with pytest.raises(scan.ScanError, match="Node.js not found"):
        scan.scan_chart_folder(tmp_path)


def test_missing_install_is_a_clear_error(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "TOOLS_DIR", tmp_path)
    with pytest.raises(scan.ScanError, match="npm ci"):
        scan.scan_chart_folder(tmp_path)


@pytest.mark.skipif(not HAVE_SCAN, reason="node or tools/scan/node_modules missing")
def test_scan_runs_and_flags_forbidden_notes(tmp_path):
    (tmp_path / "notes.chart").write_text(CHART_BROKEN, encoding="utf-8")
    (tmp_path / "song.ini").write_text("[song]\nname = Broken\nartist = Test\n", encoding="utf-8")
    r = scan.scan_chart_folder(tmp_path)
    assert r.parsed
    codes = r.by_code()
    assert "difficultyForbiddenNote" in codes
    assert r.counts()["error"] >= 1


@pytest.mark.skipif(not HAVE_SCAN, reason="node or tools/scan/node_modules missing")
def test_scan_clean_chart_has_no_errors(tmp_path):
    (tmp_path / "notes.chart").write_text(CHART_OK, encoding="utf-8")
    r = scan.scan_chart_folder(tmp_path)
    assert r.parsed
    assert r.counts()["error"] == 0
