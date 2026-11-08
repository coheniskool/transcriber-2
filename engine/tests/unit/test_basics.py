import json
from pathlib import Path

from t2 import cli, config
from t2.emit import emit


def test_emit_format(capsys):
    emit(type="progress", pct=5, note="x")
    out = capsys.readouterr().out
    assert out.endswith("\n") and out.count("\n") == 1
    assert json.loads(out) == {"type": "progress", "pct": 5, "note": "x"}


def test_config_honours_t2_data(monkeypatch, tmp_path):
    monkeypatch.setenv("T2_DATA", str(tmp_path / "d"))
    assert config.data_root() == tmp_path / "d"
    assert config.models_dir() == tmp_path / "d" / "models"
    assert config.datasets_dir().name == "datasets"
    assert config.songs_dir().name == "songs"
    assert config.out_dir().name == "out"
    assert not (tmp_path / "d").exists()  # never creates folders


def test_config_default(monkeypatch):
    monkeypatch.delenv("T2_DATA", raising=False)
    assert config.data_root() == Path(config.DEFAULT_DATA)


def test_doctor_lines_are_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("T2_DATA", str(tmp_path / "missing"))
    assert cli.main(["doctor"]) == 0
    lines = capsys.readouterr().out.splitlines()
    msgs = [json.loads(line) for line in lines]
    checks = {m.get("check") for m in msgs}
    assert {"python", "torch", "ffmpeg", "data"} <= checks
    data = next(m for m in msgs if m.get("check") == "data")
    assert data["t2_data_exists"] is False and data["free_gb"] > 0
    assert msgs[-1]["type"] == "done"


def test_doctor_survives_missing_torch(monkeypatch, capsys):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "torch":
            raise ImportError("no torch")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert cli.main(["doctor"]) == 0
    torch_msg = next(json.loads(x) for x in capsys.readouterr().out.splitlines() if '"torch"' in x)
    assert torch_msg["torch"] is None and torch_msg["cuda_available"] is False
