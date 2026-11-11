import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from t2.transcribe import strum_loader


def _run(code: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter so sys.path/sys.modules start clean."""
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_import_leaves_sys_path_alone_and_src_unimportable():
    r = _run(
        """
        import importlib.util, sys
        before = list(sys.path)
        import t2.transcribe.strum_loader as sl
        assert sys.path == before, "import changed sys.path"
        assert not any("strum" in p for p in sys.path)
        assert importlib.util.find_spec("src") is None, "a top-level src package is installed"
        assert importlib.util.find_spec("batch_pipeline") is None
        print("ok")
        """
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


def test_load_batch_pipeline_returns_vendored_module():
    r = _run(
        """
        import sys
        from pathlib import Path
        import t2.transcribe.strum_loader as sl
        bp = sl.load_batch_pipeline()
        root = sl.STRUM_ROOT.resolve()
        assert Path(bp.__file__).resolve() == root / "scripts" / "batch_pipeline.py"
        assert hasattr(bp, "BatchPipeline")
        assert sys.path[:2] == sl.strum_sys_paths()
        import src
        assert Path(src.__file__).resolve().is_relative_to(root)
        sl.load_batch_pipeline()  # idempotent: no duplicate entries
        assert sum(p in sl.strum_sys_paths() for p in sys.path) == 2
        print("ok")
        """
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().endswith("ok")


def test_vendored_strum_is_present_and_unmodified_layout():
    root = strum_loader.STRUM_ROOT
    assert (root / "scripts" / "batch_pipeline.py").is_file()
    assert (root / "src" / "__init__.py").is_file()
    assert not (root / "checkpoints").exists(), "no checkpoints inside the repo"


def test_ensure_workdir_links_configs(tmp_path):
    root = strum_loader.ensure_workdir(tmp_path / "strum")
    link = root / "configs"
    assert (root / "checkpoints").is_dir()
    assert os.path.samefile(link, strum_loader.STRUM_ROOT / "configs")
    assert (link / "onset_classifier.yaml").is_file()
    strum_loader.ensure_workdir(root)  # idempotent
    assert os.path.samefile(link, strum_loader.STRUM_ROOT / "configs")


def test_ensure_workdir_repoints_stale_link(tmp_path):
    root = tmp_path / "strum"
    other = tmp_path / "other_checkout_configs"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    root.mkdir()
    strum_loader._link_dir(root / "configs", other)
    strum_loader.ensure_workdir(root)
    assert os.path.samefile(root / "configs", strum_loader.STRUM_ROOT / "configs")
    assert (other / "keep.txt").read_text() == "x", "re-pointing must not touch the old target"


def test_ensure_workdir_refuses_real_folder(tmp_path):
    root = tmp_path / "strum"
    (root / "configs").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        strum_loader.ensure_workdir(root)


def test_strum_workdir_restores_cwd(tmp_path):
    before = Path.cwd()
    with strum_loader.strum_workdir(tmp_path / "strum") as root:
        assert Path.cwd() == root.resolve()
        assert Path("configs/onset_classifier.yaml").is_file()
    assert Path.cwd() == before
    with pytest.raises(RuntimeError), strum_loader.strum_workdir(tmp_path / "strum"):
        raise RuntimeError
    assert Path.cwd() == before


def test_strum_basic_config_is_pre_empted(monkeypatch):
    import logging

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    monkeypatch.setattr(root, "level", logging.WARNING)
    strum_loader._pre_empt_basic_config()
    logging.basicConfig(level=logging.INFO)  # what STRUM's scripts do at import
    assert root.level == logging.WARNING
    assert [h.level for h in root.handlers] == [logging.WARNING]
