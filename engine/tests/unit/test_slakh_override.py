"""R16: known-answer checks of the MIDI override aligner, on a tiny committed MIDI and synthetic audio.

The MIDI (`tests/fixtures/slakh_like/drums.mid`, 140 drum hits, no audio) stands in for a Slakh stem file.
Audio is rendered here from the MIDI's own onsets, so the true offset and tempo are known.
"""

from pathlib import Path

import numpy as np
import pytest

from t2.bench import slakh_override as S
from t2.overrides import align
from t2.overrides.tab import read_tab

FIXTURE = Path(__file__).parents[1] / "fixtures" / "slakh_like" / "drums.mid"
SR = align.SR


def bursts(times, dur, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int((dur + 0.5) * SR))
    n = int(0.12 * SR)
    k = np.arange(n) / SR
    for t in times:
        i = round(t * SR)
        if i < 0:
            continue
        y[i : i + n] += (rng.standard_normal(n) * np.exp(-k / 0.03))[: len(y) - i]
    return y.astype(np.float32)


@pytest.fixture(scope="module")
def truth():
    return read_tab(FIXTURE, "drums").times


@pytest.fixture(scope="module")
def audio(truth):
    return bursts(truth, truth[-1] + 1)


def run(path, y, case, expected):
    row, _ = S.run_case(path, y, "drums", track="fx", stem="S00", case=case, expected=expected)
    return row


def test_fixture_is_midi_only_and_small():
    assert FIXTURE.stat().st_size < 4096
    assert len(read_tab(FIXTURE, "drums").times) == 140


def test_base_is_aligned_at_zero(audio):
    row = run(FIXTURE, audio, "base", 0.0)
    assert row.outcome == "aligned", row.message
    assert abs(row.offset_s) < 0.01


@pytest.mark.parametrize("delta", [0.35, 0.8])
def test_score_started_late_is_recovered(tmp_path, audio, delta):
    late = tmp_path / "late.mid"
    S.shift_midi(FIXTURE, late, delta)
    assert read_tab(late, "drums").times[0] == pytest.approx(
        read_tab(FIXTURE, "drums").times[0] + delta, abs=0.002
    )
    row = run(late, audio, f"shift{delta}", -delta)
    assert row.outcome == "aligned", row.message
    assert abs(row.error_ms) < 10


def test_audio_started_late_is_recovered(truth, audio):
    delayed = np.concatenate([np.zeros(round(0.2 * SR), dtype=audio.dtype), audio])
    row = run(FIXTURE, delayed, "shift-0.20", 0.2)
    assert row.outcome == "aligned", row.message


@pytest.mark.parametrize("factor", [1.02, 1.05, 1.10])
def test_tempo_stretch_never_passes_silently(tmp_path, audio, factor):
    """A constant offset cannot fix a tempo mismatch: refuse (clear reason) or flag drift, never pass."""
    slow = tmp_path / "slow.mid"
    S.stretch_midi(FIXTURE, slow, factor)
    assert read_tab(slow, "drums").times[-1] == pytest.approx(
        read_tab(FIXTURE, "drums").times[-1] * factor, rel=1e-3
    )
    row = run(slow, audio, f"stretch{factor}", None)
    assert row.outcome in ("refused", "flagged"), row.message
    assert row.message  # a stated reason, not an empty refusal
    assert not row.within_20ms


def test_stretch_without_tempo_event_assumes_120(tmp_path):
    import mido

    mf = mido.MidiFile(ticks_per_beat=480)
    mf.tracks.append(
        mido.MidiTrack(
            [
                mido.Message("note_on", note=36, velocity=90, time=480),
                mido.Message("note_off", note=36, velocity=0, time=10),
            ]
        )
    )
    src, dst = tmp_path / "a.mid", tmp_path / "b.mid"
    mf.save(str(src))
    S.stretch_midi(src, dst, 2.0)
    assert read_tab(dst, "bass").times[0] == pytest.approx(1.0, abs=1e-3)  # 1 beat at 60 bpm


def test_classify_names_the_failure_kinds():
    def res(**kw):
        base = {
            "offset_s": 0.0, "xcorr_offset_s": 0.0, "method_gap_s": 0.0, "ncc": 0.5,
            "peak_ratio": 2.0, "n_ref": 100, "n_matched": 95, "match_rate": 0.95,
            "residual_median_s": 0.002, "residual_p90_s": 0.005, "n_audio_onsets": 100,
            "window_spread_s": 0.002, "ok": True,
        }  # fmt: skip
        base.update(kw)
        return align.AlignResult(**base)

    assert S.classify(res(), 0.0)[0] == "aligned"
    assert S.classify(res(offset_s=0.04), 0.0)[0] == "WRONG"  # tight, wrong, not the base case
    assert S.classify(res(offset_s=0.04), 0.0, base=True)[0] == "biased"
    assert S.classify(res(), None)[0] == "WRONG"  # a stretch reported tight
    out, msg = S.classify(res(window_spread_s=0.09), None)
    assert out == "flagged" and "drifts 90 ms" in msg
    out, msg = S.classify(res(ok=False, reason="no clear correlation peak"), 0.0)
    assert out == "refused" and "no clear correlation peak" in msg
