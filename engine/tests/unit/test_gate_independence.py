"""G1 (SPEC-chart-gate.md section 2.1): the gate never uses STRUM, a detector under test, the transcribers or
separation output. Checked two ways: the gate modules' own imports (static), and `sys.modules` after a real
gate run on a synthetic song in a fresh interpreter (transitive, so the aligner's decoder counts)."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

GATE_DIR = Path(__file__).resolve().parents[2] / "t2" / "gate"
BANNED = ("t2.transcribe", "t2.separate", "t2.detect", "strum", "vendor")


def banned(name: str) -> bool:
    return any(name == b or name.startswith(b + ".") for b in BANNED)


@pytest.mark.parametrize("path", sorted(GATE_DIR.glob("*.py")), ids=lambda p: p.name)
def test_gate_module_imports_nothing_banned(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        for n in names:
            assert not banned(n), f"{path.name} imports {n}"


def test_aligner_decoder_lives_outside_separation():
    from t2 import audio_io
    from t2.overrides import align  # noqa: F401
    from t2.separate import audio as sep_audio

    assert sep_audio.load_audio is audio_io.load_audio  # re-export keeps old callers working
    src = (Path(align.__file__)).read_text(encoding="utf-8")
    assert "t2.separate" not in src


RUN = r"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, {tests!r})
from gate_synth import make_song
from t2.gate.batch import gate_song
from t2.gate.config import load_thresholds
d = Path(tempfile.mkdtemp()) / "s"
make_song(d, 3)
row = gate_song({{"id": "x", "path": str(d), "match_pass": True, "tier": 1, "diffs_drums": "X",
                 "notes_drums": 400}}, load_thresholds(), {{}}, {{}}, set(), ["drums"])[0]
print("STATUS", row["status"])
bad = sorted(m for m in sys.modules if m.split(".")[0] in ("strum", "vendor")
             or m.startswith(("t2.separate", "t2.transcribe", "t2.detect")))
print("BANNED", bad)
"""


def test_gate_run_loads_no_banned_module():
    code = RUN.format(tests=str(Path(__file__).parent))
    p = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; sys.path.insert(0, %r)\n%s" % (str(GATE_DIR.parents[1]), code)],
        capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    assert p.returncode == 0, p.stderr[-800:]
    assert "BANNED []" in p.stdout, p.stdout
    assert "STATUS" in p.stdout
