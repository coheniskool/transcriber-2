"""Unit tests for t2.jobs (T8c): cache keys, invalidation, failure isolation (F2.1, AC6, AC7)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from t2.jobs import MANIFEST, Stage, StageContext, run_stages
from t2.util.errors import StageError


class Counter:
    """Counts calls per stage name."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def stage(self, name: str, deps: tuple[str, ...] = (), **kw) -> Stage:
        def run(ctx: StageContext, inputs: dict) -> dict:
            self.calls[name] = self.calls.get(name, 0) + 1
            return {"name": name, "up": sorted(inputs)}

        return Stage(name=name, version=kw.pop("version", "1"), run=run, deps=deps, **kw)


@pytest.fixture
def audio(tmp_path: Path) -> Path:
    p = tmp_path / "a.wav"
    p.write_bytes(b"audio-one")
    return p


def chain(c: Counter, **over) -> list[Stage]:
    return [
        c.stage("A"),
        c.stage("B", ("A",), **over.get("B", {})),
        c.stage("C", ("B",), **over.get("C", {})),
    ]


def hits(rec) -> dict[str, bool]:
    return {r.stage: r.hit for r in rec.stages}


def test_rerun_all_hits(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c), audio, root)
    rec = run_stages(chain(c), audio, root)
    assert hits(rec) == {"A": True, "B": True, "C": True}
    assert c.calls == {"A": 1, "B": 1, "C": 1}
    assert rec.get("C").outputs == {"name": "C", "up": ["B"]}
    assert all(r.seconds >= 0 for r in rec.stages)


def test_setting_change_invalidates_stage_and_later(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c), audio, root)
    rec = run_stages(chain(c, B={"settings": {"k": 2}}), audio, root)
    assert hits(rec) == {"A": True, "B": False, "C": False}


def test_version_bump_invalidates_downstream(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c), audio, root)
    rec = run_stages(chain(c, B={"version": "2"}), audio, root)
    assert hits(rec) == {"A": True, "B": False, "C": False}


def test_settings_key_order_irrelevant(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c, B={"settings": {"a": 1, "b": 2}}), audio, root)
    rec = run_stages(chain(c, B={"settings": {"b": 2, "a": 1}}), audio, root)
    assert hits(rec)["B"] is True


def test_different_audio_all_miss(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c), audio, root)
    other = tmp_path / "b.wav"
    other.write_bytes(b"audio-two")
    rec = run_stages(chain(c), other, root)
    assert hits(rec) == {"A": False, "B": False, "C": False}


def test_half_written_entry_is_miss(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    rec = run_stages(chain(c), audio, root)
    (root / "B" / rec.get("B").key / MANIFEST).unlink()
    rec2 = run_stages(chain(c), audio, root)
    assert hits(rec2) == {"A": True, "B": False, "C": True}
    assert c.calls["B"] == 2


def test_failure_isolation(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"

    def boom(ctx, inputs):
        raise StageError("B", "detector died", remedy="reinstall")

    stages = [
        c.stage("A"),
        replace(c.stage("B", ("A",)), run=boom),
        c.stage("C", ("B",)),
        c.stage("D", ("A",)),
    ]
    rec = run_stages(stages, audio, root)
    assert rec.get("B").status == "failed"
    assert (rec.get("B").error, rec.get("B").remedy) == ("detector died", "reinstall")
    assert rec.get("C").status == "skipped"
    assert rec.get("D").status == "ok"
    assert "C" not in c.calls
    assert not (root / "B" / rec.get("B").key).exists()
    rec2 = run_stages(stages, audio, root)
    assert rec2.get("B").status == "failed" and not rec2.get("B").hit


def test_force_reruns_stage_and_downstream(audio, tmp_path):
    c = Counter()
    root = tmp_path / "cache"
    run_stages(chain(c), audio, root)
    rec = run_stages(chain(c), audio, root, force=["B"])
    assert hits(rec) == {"A": True, "B": False, "C": False}
    with pytest.raises(ValueError):
        run_stages(chain(c), audio, root, force=["nope"])


def test_refresh_only_for_stages_named_in_force(audio, tmp_path):
    """`ctx.refresh` tells a stage with its own outside cache (separation) to recompute; only the
    stages named in `force` get it, downstream stages re-run but may reuse such a cache."""
    seen: dict[str, bool] = {}

    def stage(name: str, deps: tuple[str, ...] = ()) -> Stage:
        def run(ctx: StageContext, inputs: dict) -> dict:
            seen[name] = ctx.refresh
            return {"name": name}

        return Stage(name=name, version="1", run=run, deps=deps)

    stages = [stage("A"), stage("B", ("A",)), stage("C", ("B",))]
    root = tmp_path / "cache"
    run_stages(stages, audio, root)
    assert seen == {"A": False, "B": False, "C": False}
    seen.clear()
    run_stages(stages, audio, root, force=["B"])
    assert seen == {"B": True, "C": False}


def test_entry_with_a_missing_file_is_a_miss(audio, tmp_path):
    """A complete entry whose own file was deleted or truncated re-runs instead of returning
    outputs that point at nothing (T8d finding)."""
    calls = []

    def run(ctx: StageContext, inputs: dict) -> dict:
        calls.append(1)
        (ctx.entry_dir / "out.bin").write_bytes(b"12345")
        return {"file": "out.bin"}

    stages = [Stage(name="A", version="1", run=run)]
    root = tmp_path / "cache"
    run_stages(stages, audio, root)
    (f,) = root.rglob("out.bin")
    f.unlink()
    rec = run_stages(stages, audio, root)
    assert hits(rec) == {"A": False} and len(calls) == 2
    f.write_bytes(b"12")  # truncated
    rec = run_stages(stages, audio, root)
    assert hits(rec) == {"A": False} and len(calls) == 3
    rec = run_stages(stages, audio, root)
    assert hits(rec) == {"A": True} and len(calls) == 3


def test_bad_graph(audio, tmp_path):
    c = Counter()
    with pytest.raises(ValueError):
        run_stages([c.stage("A", ("B",)), c.stage("B", ("A",))], audio, tmp_path)
    with pytest.raises(ValueError):
        run_stages([c.stage("A", ("Z",))], audio, tmp_path)


def test_stage_files_survive_in_entry(audio, tmp_path):
    def run(ctx, inputs):
        (ctx.entry_dir / "x.txt").write_text("hi")
        return {"file": "x.txt"}

    root = tmp_path / "cache"
    rec = run_stages([Stage("F", "1", run)], audio, root)
    assert (root / "F" / rec.get("F").key / "x.txt").read_text() == "hi"


def test_emit_lines_are_json(audio, tmp_path, capsys):
    c = Counter()
    run_stages(chain(c), audio, tmp_path / "cache")
    run_stages(chain(c), audio, tmp_path / "cache")
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines
    msgs = [json.loads(line) for line in lines]
    assert {m["type"] for m in msgs} >= {"progress", "info", "done"}


def test_real_wav_two_stage(tmp_path, capsys):
    """Real 1 s WAV (synthesised, not committed): stage 1 reads the audio hash."""
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "t.wav"
    sf.write(wav, (np.sin(np.linspace(0, 2765, 16000)) * 0.3).astype("float32"), 16000)

    def ingest(ctx, inputs):
        return {"audio_hash": ctx.audio_hash}

    def second(ctx, inputs):
        return {"seen": inputs["ingest"]["audio_hash"]}

    stages = [Stage("ingest", "1", ingest), Stage("second", "1", second, deps=("ingest",))]
    r1 = run_stages(stages, wav, tmp_path / "c")
    r2 = run_stages(stages, wav, tmp_path / "c")
    capsys.readouterr()
    assert r2.get("second").outputs["seen"] == r1.audio_hash
    assert all(r.hit for r in r2.stages)
    print(json.dumps(r2.to_dict(), indent=1))
