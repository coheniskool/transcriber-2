"""T13c: `detect.tempo` / `detect.sections` fill `song.tempo`, `song.sections` and the review list.

The fixtures are click tracks rendered here (no vendored audio): one at a constant 120 BPM, one that
goes 120 -> 140 BPM at 30 s. The GPU beat tracker is replaced by a click detector that reads the
rendered audio, and STRUM's tempo analysis by a fixed grid (constant 120 BPM, as STRUM's global
analysis reports when it misses a change), so the flag is judged on real audio and the real
`reconcile_tempo`, with no model loaded.
"""

import numpy as np
import pytest
import soundfile as sf

from t2 import pipeline
from t2.detect import song as song_detect
from t2.detect import strum_tempo, tempo_map
from t2.jobs import Stage, run_stages
from t2.schema import io
from t2.schema.events import Section
from t2.util.errors import StageError

REAL_LOAD_ADAPTER = tempo_map.load_sections_adapter  # before conftest's autouse fake

SR = 22050
PHASE = 0.1  # first click, seconds
DURATION = 60.0


def render_clicks(times: list[float], duration: float = DURATION) -> np.ndarray:
    """A mono click track: a 15 ms decaying noise burst at each time."""
    audio = np.zeros(int(duration * SR), dtype=np.float32)
    rng = np.random.default_rng(3)
    n = int(0.015 * SR)
    burst = (rng.standard_normal(n) * np.exp(-np.linspace(0, 6, n))).astype(np.float32)
    for t in times:
        i = round(t * SR)
        audio[i : i + n] += burst[: len(audio[i : i + n])]
    return audio


def click_times(segments: list[tuple[float, float]], duration: float = DURATION) -> list[float]:
    """Click times for (start second, bpm) segments; the first click is at the first start."""
    out: list[float] = []
    for k, (start, bpm) in enumerate(segments):
        end = segments[k + 1][0] if k + 1 < len(segments) else duration - 0.5
        t = start
        while t < end - 1e-9:
            out.append(round(t, 5))
            t += 60.0 / bpm
    return out


def detect_clicks(audio: np.ndarray, sr: int) -> np.ndarray:
    """Beat times from the click track: first sample over the threshold, 0.2 s refractory."""
    hot = np.flatnonzero(np.abs(audio) > 0.5)
    out: list[float] = []
    for i in hot:
        if not out or i / sr - out[-1] > 0.2:
            out.append(i / sr)
    return np.array(out)


def fake_rhythm_stage() -> Stage:
    """`detect.rhythm` that tracks the clicks in the audio (stands in for beat-this on the GPU)."""

    def run(ctx, _inputs):
        audio, sr = sf.read(str(ctx.audio_path), dtype="float32")
        times = detect_clicks(audio, sr)
        return {
            "beats": [
                {"time": float(t), "downbeat": i % 4 == 0, "confidence": 0.9}
                for i, t in enumerate(times)
            ]
        }

    return Stage(song_detect.RHYTHM, "1", run, deps=("ingest",))


def strum_stage(tempo: dict) -> Stage:
    return strum_tempo.strum_tempo_stage(lambda _mix: tempo)


STRUM_CONSTANT = {
    "tempo_bpm": 120.0,
    "phase_offset_ms": PHASE * 1000,
    "tempo_events": [],
    "source": "fake",
}


def run_tempo(tmp_path, times, strum=STRUM_CONSTANT, sections_adapter=None):
    wav = tmp_path / "clicks.wav"
    sf.write(str(wav), render_clicks(times), SR)
    stages = [
        pipeline.ingest_stage(),
        strum_stage(strum),
        fake_rhythm_stage(),
        tempo_map.tempo_stage("strum"),
        tempo_map.sections_stage(sections_adapter or _one_section),
    ]
    return wav, run_stages(stages, wav, tmp_path / "cache", emit_done=False)


def _one_section(_mix, **_kw):
    from types import SimpleNamespace

    return SimpleNamespace(
        sections=[Section(0.0, "Intro", 30.0), Section(30.0, "Verse", DURATION)],
        seconds=0.1,
        warnings=[],
        settings={"method": "fake"},
    )


def assemble(rec, wav):
    ing = rec.get("ingest").outputs
    af = pipeline.assemble("clicks.wav", rec, ing, seconds=1.0, source_path="source.wav")
    return af


STEADY = click_times([(PHASE, 120.0)])
CHANGE = click_times([(PHASE, 120.0), (30.1, 140.0)])


def test_flag_fires_on_the_tempo_change_fixture(tmp_path):
    wav, rec = run_tempo(tmp_path, CHANGE)
    af = assemble(rec, wav)
    assert af.song.tempo.status == "ok"
    spans = [s for s in af.review if s.target == "song.tempo"]
    assert len(spans) == 1
    s = spans[0]
    assert "tempo_disagreement" in s.flags and "bpm" in s.flags
    assert s.start == pytest.approx(30.1, abs=3.0) and s.end > 55.0
    assert s.detector == "t2.tempo.reconcile"
    assert af.song.tempo.confidence is not None and af.song.tempo.confidence < 1.0
    assert io.validate(io.to_dict(af)) == []


def test_flag_stays_quiet_on_the_constant_fixture(tmp_path):
    wav, rec = run_tempo(tmp_path, STEADY)
    af = assemble(rec, wav)
    assert af.review == []
    assert af.song.tempo.confidence == 1.0
    tm = af.song.tempo.value
    assert [(t.time, t.bpm) for t in tm.tempos] == [(PHASE, 120.0)]
    assert [(s.numerator, s.denominator) for s in tm.time_signatures] == [(4, 4)]
    assert len(tm.beats) == len(STEADY) and tm.beats[0].downbeat
    assert io.validate(io.to_dict(af)) == []


def test_flag_stays_quiet_when_strum_has_the_change(tmp_path):
    strum = {**STRUM_CONSTANT, "tempo_events": [[0.0, 120.0], [30.1, 140.0]]}
    wav, rec = run_tempo(tmp_path, CHANGE, strum=strum)
    af = assemble(rec, wav)
    assert af.review == []
    assert [t.bpm for t in af.song.tempo.value.tempos] == [120.0, 140.0]


def test_sections_land_in_the_file(tmp_path):
    wav, rec = run_tempo(tmp_path, STEADY)
    af = assemble(rec, wav)
    sec = af.song.sections
    assert sec.status == "ok" and sec.by.detector == "strum.sections"
    assert [(s.name, s.start, s.end) for s in sec.value] == [
        ("Intro", 0.0, 30.0),
        ("Verse", 30.0, DURATION),
    ]
    assert sec.by.settings == {"method": "fake"}


def test_sections_use_strum_tempo(tmp_path):
    seen = {}

    def adapter(mix, **kw):
        seen.update(kw)
        return _one_section(mix)

    run_tempo(tmp_path, STEADY, sections_adapter=adapter)
    assert seen["tempo_bpm"] == 120.0 and seen["phase_offset_ms"] == pytest.approx(100.0)


def test_cache_round_trip_keeps_the_spans(tmp_path):
    run_tempo(tmp_path, CHANGE)
    wav = tmp_path / "clicks.wav"
    stages = [
        pipeline.ingest_stage(),
        strum_stage(STRUM_CONSTANT),
        fake_rhythm_stage(),
        tempo_map.tempo_stage("strum"),
        tempo_map.sections_stage(_one_section),
    ]
    rec = run_stages(stages, wav, tmp_path / "cache", emit_done=False)
    assert rec.get(tempo_map.TEMPO_STAGE).hit
    af = assemble(rec, wav)
    assert len(af.review) == 1 and "bpm" in af.review[0].flags
    assert io.validate(io.to_dict(af)) == []


def test_failed_rhythm_falls_back_to_strum_map_without_spans(tmp_path):
    wav = tmp_path / "clicks.wav"
    sf.write(str(wav), render_clicks(STEADY), SR)

    def boom(_ctx, _inputs):
        raise StageError(song_detect.RHYTHM, "no beat-this", remedy="install it")

    stages = [
        pipeline.ingest_stage(),
        strum_stage(STRUM_CONSTANT),
        Stage(song_detect.RHYTHM, "1", boom, deps=("ingest",)),
        tempo_map.tempo_stage("strum"),
        tempo_map.sections_stage(_one_section),
    ]
    rec = run_stages(stages, wav, tmp_path / "cache", emit_done=False)
    assert rec.get(tempo_map.TEMPO_STAGE).status == "skipped"
    af = assemble(rec, wav)
    t = af.song.tempo
    assert t.status == "ok" and t.confidence is None and t.by.settings["cross_check"] == "none"
    assert t.value.beats == [] and af.review == []
    assert af.song.sections.status == "ok"  # independent of rhythm
    assert io.validate(io.to_dict(af)) == []


def test_failed_strum_tempo_marks_both_fields_skipped(tmp_path):
    wav = tmp_path / "clicks.wav"
    sf.write(str(wav), render_clicks(STEADY), SR)

    def bad(_mix):
        raise RuntimeError("STRUM exploded")

    stages = [
        pipeline.ingest_stage(),
        strum_tempo.strum_tempo_stage(bad),
        fake_rhythm_stage(),
        tempo_map.tempo_stage("strum"),
        tempo_map.sections_stage(_one_section),
    ]
    rec = run_stages(stages, wav, tmp_path / "cache", emit_done=False)
    af = assemble(rec, wav)
    assert af.song.tempo.status == "skipped" and af.song.tempo.value is None
    assert af.song.sections.status == "skipped"
    assert io.validate(io.to_dict(af)) == []


def test_sections_adapter_error_is_a_failed_field_with_remedy(tmp_path):
    class SectionError(RuntimeError):
        remedy = "try a wav copy"

    def adapter(_mix, **_kw):
        raise SectionError("no sections")

    wav, rec = run_tempo(tmp_path, STEADY, sections_adapter=adapter)
    af = assemble(rec, wav)
    s = af.song.sections
    assert s.status == "failed" and s.remedy == "try a wav copy" and "no sections" in s.error
    assert af.song.tempo.status == "ok"
    assert io.validate(io.to_dict(af)) == []


def test_missing_sections_module_is_a_failed_stage(monkeypatch):
    def fail(name, *a, **k):
        raise ImportError("nope")

    monkeypatch.setattr(tempo_map.importlib, "import_module", fail)
    with pytest.raises(StageError) as e:
        REAL_LOAD_ADAPTER()
    assert "T13b" in e.value.remedy


def test_stage_names_are_listed_for_force():
    names = pipeline.all_stage_names()
    assert names.index("detect.tempo") > names.index("detect.rhythm")
    assert "detect.sections" in names
    assert {s.name for s in pipeline.build_stages()} >= {"detect.tempo", "detect.sections"}
