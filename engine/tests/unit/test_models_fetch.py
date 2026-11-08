import hashlib
import json

import pytest

from t2 import cli, models

CONTENT = {hf: f"weights for {hf}".encode() * (i + 1) for i, (hf, _) in enumerate(models.FILES)}
EXPECTED = {
    hf: models.Expected(size=len(b), sha256=hashlib.sha256(b).hexdigest())
    for hf, b in CONTENT.items()
}


class FakeHub:
    """Stands in for the HF API and the HTTP download; counts every call."""

    def __init__(self, content=CONTENT):
        self.content = content
        self.metadata_calls = 0
        self.downloads: list[tuple[str, int]] = []  # (hf_path, resumed_from)

    def metadata(self, paths):
        self.metadata_calls += 1
        return {p: EXPECTED[p] for p in paths}

    def download(self, hf_path, part, expected_size):
        have = part.stat().st_size if part.exists() else 0
        self.downloads.append((hf_path, have))
        with part.open("ab") as f:
            f.write(self.content[hf_path][have:])


def _fetch(root, hub, **kw):
    return models.fetch(root, metadata=hub.metadata, download=hub.download, **kw)


def test_first_run_downloads_all_second_run_nothing(tmp_path):
    hub = FakeHub()
    s1 = _fetch(tmp_path, hub)
    assert s1["downloaded"] == len(models.FILES) and s1["present"] == 0
    for hf, local in models.FILES:
        assert (tmp_path / "checkpoints" / local).read_bytes() == CONTENT[hf]
    assert not list(tmp_path.rglob("*.part"))

    hub2 = FakeHub()
    s2 = _fetch(tmp_path, hub2)
    assert s2["downloaded"] == 0 and s2["present"] == len(models.FILES)
    assert hub2.downloads == [] and hub2.metadata_calls == 0  # no network at all


def test_missing_file_is_the_only_one_downloaded(tmp_path):
    _fetch(tmp_path, FakeHub())
    hf, local = models.FILES[3]
    (tmp_path / "checkpoints" / local).unlink()
    hub = FakeHub()
    s = _fetch(tmp_path, hub)
    assert [d[0] for d in hub.downloads] == [hf]
    assert s["downloaded"] == 1 and s["present"] == len(models.FILES) - 1


def test_resume_from_part_file(tmp_path):
    hf, local = models.FILES[0]
    part = tmp_path / "checkpoints" / (local + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(CONTENT[hf][:5])
    hub = FakeHub()
    s = _fetch(tmp_path, hub)
    assert (hf, 5) in hub.downloads
    assert (tmp_path / "checkpoints" / local).read_bytes() == CONTENT[hf]
    assert s["downloaded_bytes"] == sum(e.size for e in EXPECTED.values()) - 5


def test_unrecorded_file_with_right_hash_is_kept(tmp_path):
    hf, local = models.FILES[1]
    dest = tmp_path / "checkpoints" / local
    dest.parent.mkdir(parents=True)
    dest.write_bytes(CONTENT[hf])
    hub = FakeHub()
    _fetch(tmp_path, hub)
    assert hf not in [d[0] for d in hub.downloads]


def test_bad_hash_fails_and_leaves_nothing(tmp_path):
    hf, local = models.FILES[0]
    bad = dict(CONTENT)
    bad[hf] = b"X" * len(CONTENT[hf])  # right size, wrong bytes
    with pytest.raises(RuntimeError, match="sha256"):
        _fetch(tmp_path, FakeHub(bad))
    assert not (tmp_path / "checkpoints" / local).exists()
    assert not (tmp_path / "checkpoints" / (local + ".part")).exists()


def test_verify_rehashes_and_replaces_corrupt_file(tmp_path):
    _fetch(tmp_path, FakeHub())
    hf, local = models.FILES[2]
    dest = tmp_path / "checkpoints" / local
    dest.write_bytes(b"Z" * len(CONTENT[hf]))  # same size: only a re-hash notices
    assert _fetch(tmp_path, FakeHub())["downloaded"] == 0
    hub = FakeHub()
    s = _fetch(tmp_path, hub, verify=True)
    assert [d[0] for d in hub.downloads] == [hf] and s["downloaded"] == 1
    assert dest.read_bytes() == CONTENT[hf]


def test_manifest_from_other_revision_is_ignored(tmp_path):
    _fetch(tmp_path, FakeHub())
    m = tmp_path / "manifest.json"
    data = json.loads(m.read_text())
    data["revision"] = "0" * 40
    m.write_text(json.dumps(data))
    hub = FakeHub()
    s = _fetch(tmp_path, hub)
    assert hub.metadata_calls == 1 and hub.downloads == []  # re-hashed, not re-downloaded
    assert s["present"] == len(models.FILES)


def test_hf_layout_maps_to_strum_layout():
    locals_ = [local for _, local in models.FILES]
    assert len(set(locals_)) == len(locals_)
    assert "drums_v14/best.pt" in locals_
    assert "onset_classifier/best_f1.pt" in locals_
    assert "guitar_v2/guitar_v2_onset/best.pt" in locals_


def test_cli_fetch_emits_json_done(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("T2_DATA", str(tmp_path))
    hub = FakeHub()
    real = models.fetch
    monkeypatch.setattr(
        models, "fetch", lambda **kw: real(metadata=hub.metadata, download=hub.download, **kw)
    )
    assert cli.main(["models", "fetch"]) == 0
    msgs = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert msgs[-1]["type"] == "done" and msgs[-1]["downloaded"] == len(models.FILES)
    assert (tmp_path / "models" / "strum" / "manifest.json").is_file()


def test_cli_fetch_error_is_a_json_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("T2_DATA", str(tmp_path))

    def boom(**kw):
        raise RuntimeError("network down")

    monkeypatch.setattr(models, "fetch", boom)
    assert cli.main(["models", "fetch"]) == 1
    msg = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert msg == {"type": "error", "command": "models fetch", "message": "network down"}
