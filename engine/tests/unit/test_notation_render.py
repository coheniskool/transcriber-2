# Copied from piano-transcriber v1 (C:/Users/aaron/Projects/piano-transcriber @ 53bfcc8, tests/unit/test_render.py).
# Changes: import paths (piano_transcriber -> t2).
"""Tests for the MuseScore CLI wrapper (T18). MuseScore itself is mocked
here for speed; see tests/integration for the real, slow exercise that
caught the two behaviors this module exists to work around: a bad file
hangs MuseScore indefinitely (hence the mandatory timeout), and it happily
reports success while writing nothing for some inputs."""

import subprocess
import types
from pathlib import Path

import pytest

from t2.notation.render import render
from t2.util.errors import StageError


def _fake_run(*, returncode=0, stdout="", stderr="", creates_dest=True):
    """A stand-in for subprocess.run that optionally touches `dest`, matching
    what a real MuseScore invocation with `-o dest` would do."""

    def run(cmd, **kwargs):
        if creates_dest:
            dest = Path(cmd[cmd.index("-o") + 1])
            dest.write_bytes(b"fake output")
        return types.SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    return run


class TestMissingDependencies:
    def test_raises_when_musescore_is_not_installed(self, tmp_path, monkeypatch):
        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: None)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        with pytest.raises(StageError) as exc_info:
            render(source, tmp_path / "out.pdf")

        assert exc_info.value.stage == "render"

    def test_raises_when_source_is_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: tmp_path / "mscore.exe")

        with pytest.raises(StageError, match="not found"):
            render(tmp_path / "nope.musicxml", tmp_path / "out.pdf")


class TestSuccess:
    def _install(self, monkeypatch, tmp_path, **run_kwargs):
        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: tmp_path / "mscore.exe")
        monkeypatch.setattr(subprocess, "run", _fake_run(**run_kwargs))

    def test_returns_the_destination_path(self, tmp_path, monkeypatch):
        self._install(monkeypatch, tmp_path)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")
        dest = tmp_path / "out" / "out.pdf"

        result = render(source, dest)

        assert result == dest
        assert dest.exists()

    def test_creates_parent_directories(self, tmp_path, monkeypatch):
        self._install(monkeypatch, tmp_path)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        render(source, tmp_path / "deeply" / "nested" / "out.pdf")

        assert (tmp_path / "deeply" / "nested" / "out.pdf").exists()


class TestFailure:
    def _install(self, monkeypatch, tmp_path, **run_kwargs):
        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: tmp_path / "mscore.exe")
        monkeypatch.setattr(subprocess, "run", _fake_run(**run_kwargs))

    def test_nonzero_exit_code_raises(self, tmp_path, monkeypatch):
        self._install(monkeypatch, tmp_path, returncode=1, stderr="fatal: bad input\n")
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        with pytest.raises(StageError, match="bad input"):
            render(source, tmp_path / "out.pdf")

    def test_zero_exit_but_no_output_file_still_raises(self, tmp_path, monkeypatch):
        """Guards against MuseScore reporting success while writing nothing —
        the timeout path isn't the only way this tool lies about success."""
        self._install(monkeypatch, tmp_path, returncode=0, creates_dest=False)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        with pytest.raises(StageError):
            render(source, tmp_path / "out.pdf")

    def test_timeout_raises_stage_error_not_the_raw_exception(self, tmp_path, monkeypatch):
        """The real hazard this wrapper exists for: a malformed input hangs
        MuseScore on a modal dialog with no one to click it. Verified
        directly against the real CLI, not assumed."""
        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: tmp_path / "mscore.exe")

        def timeout(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 1))

        monkeypatch.setattr(subprocess, "run", timeout)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        with pytest.raises(StageError, match="did not finish"):
            render(source, tmp_path / "out.pdf", timeout=1)

    def test_error_message_surfaces_the_last_nonblank_line(self, tmp_path, monkeypatch):
        self._install(
            monkeypatch,
            tmp_path,
            returncode=1,
            stderr="warning: something\nfatal: the actual reason\n\n",
        )
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")

        with pytest.raises(StageError, match="the actual reason"):
            render(source, tmp_path / "out.pdf")


class TestCommandConstruction:
    def test_passes_force_and_output_flag(self, tmp_path, monkeypatch):
        captured = {}

        def run(cmd, **kwargs):
            captured["cmd"] = cmd
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"x")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        monkeypatch.setattr("t2.notation.render.find_musescore", lambda: tmp_path / "mscore.exe")
        monkeypatch.setattr(subprocess, "run", run)
        source = tmp_path / "in.musicxml"
        source.write_text("<score/>")
        dest = tmp_path / "out.pdf"

        render(source, dest)

        assert "--force" in captured["cmd"]
        assert str(source) in captured["cmd"]
        assert str(dest) in captured["cmd"]
