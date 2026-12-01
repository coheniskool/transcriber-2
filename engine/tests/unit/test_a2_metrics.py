"""R27: vocals/keys/sustain readers and A2 metrics (identity, empty and mutation cases, real charts)."""

from __future__ import annotations

import random
from pathlib import Path

import mido
import pytest

from t2.bench.a2_metrics import (
    canonicalise_sustains,
    five_fret_metrics,
    lyric_words,
    score_sustains,
    score_vocals,
)
from t2.overrides.chart_ref import read_beat_fn, read_chart_part, read_chart_vocals
from t2.schema.events import Lyric, Note, NoteFlag, Span, SpanKind, Track

SEEDS = [20261201 + i for i in range(5)]


# ── synthetic charts ────────────────────────────────────────────────────────────


def vocal_track(n: int = 300, seed: int = 1) -> Track:
    rng = random.Random(seed)
    t, notes, lyrics, spans = 1.0, [], [], []
    words = ["hel-", "lo", "dark", "ness", "my", "old=", "friend", "sing#", "a", "song^"]
    start = t
    for i in range(n):
        dur = rng.uniform(0.15, 0.6)
        txt = words[i % len(words)]
        flags = (NoteFlag.PITCHLESS,) if txt.endswith(("#", "^")) else ()
        pitch = rng.randint(48, 72)
        notes.append(Note(onset=t, offset=t + dur, pitch=pitch, flags=flags))
        lyrics.append(Lyric(time=t, text=txt, end=t + dur))
        t += dur + rng.uniform(0.2, 0.5)
        if i % 10 == 9:
            spans.append(Span(SpanKind.PHRASE, start, t - 0.1))
            start = t + 0.5
            t += 1.0
    return Track(part="vocals", notes=notes, lyrics=lyrics, spans=spans)


def shifted(tr: Track, dt: float = 0.0, dp: int = 0, frac: float = 0.0, seed: int = 0) -> Track:
    rng = random.Random(seed)
    notes = []
    for n in tr.notes:
        bump = dp if rng.random() < frac or frac == 0.0 else 0
        notes.append(
            Note(n.onset + dt, n.offset + dt, None if n.pitch is None else n.pitch + bump,
                 flags=n.flags)
        )  # fmt: skip
    return Track(
        part="vocals",
        notes=notes,
        lyrics=[Lyric(l.time + dt, l.text) for l in tr.lyrics],
        spans=[Span(s.kind, s.start + dt, s.end + dt) for s in tr.spans],
    )


# ── vocals: identity, empty, mutations ──────────────────────────────────────────


def test_vocals_identity():
    ref = vocal_track()
    s = score_vocals(ref, ref)
    for name in ("conp", "conp_folded", "con100", "phrase_f1"):
        assert getattr(s, name).f1 == pytest.approx(1.0), name
    assert s.pitchless_agreement == pytest.approx(1.0)
    assert s.word_mean_abs_err_s == pytest.approx(0.0)
    assert s.word_share_within == pytest.approx(1.0)
    assert s.words_aligned_share == pytest.approx(1.0)


def test_vocals_empty_prediction():
    ref = vocal_track()
    s = score_vocals(ref, Track(part="vocals"))
    assert s.conp.recall == 0.0 and s.conp.f1 == 0.0 and s.conp.precision is None
    assert s.con100.f1 == 0.0
    assert s.phrase_f1.f1 == 0.0
    assert s.pitchless_agreement is None
    assert s.word_mean_abs_err_s is None and s.words_aligned_share == 0.0


def test_vocals_empty_reference_not_scored():
    s = score_vocals(Track(part="vocals"), vocal_track())
    assert s.conp.recall is None and s.conp.f1 is None


def test_octave_shift_conp_falls_folded_unchanged():
    ref = vocal_track()
    for k in (0.1, 0.25, 0.5):
        conps, folded = [], []
        for seed in SEEDS:
            s = score_vocals(ref, shifted(ref, dp=12, frac=k, seed=seed))
            conps.append(s.conp.f1)
            folded.append(s.conp_folded.f1)
        assert sum(conps) / 5 == pytest.approx(1 - k, abs=0.04)
        assert all(f == pytest.approx(1.0) for f in folded)
        assert s.con100.f1 == pytest.approx(1.0)


def test_semitone_window_is_inclusive_and_two_is_out():
    ref = vocal_track(40)
    assert score_vocals(ref, shifted(ref, dp=1)).conp.f1 == pytest.approx(1.0)
    assert score_vocals(ref, shifted(ref, dp=2)).conp.f1 == 0.0
    assert score_vocals(ref, shifted(ref, dp=2)).con100.f1 == pytest.approx(1.0)


def test_global_shift_cliff_and_offset_correction():
    ref = vocal_track(60)
    assert score_vocals(ref, shifted(ref, dt=0.040)).conp.f1 == pytest.approx(1.0)
    assert score_vocals(ref, shifted(ref, dt=0.060)).conp.f1 == 0.0
    # a stated alignment offset a (audio = chart + a) is removed before matching
    assert score_vocals(ref, shifted(ref, dt=0.300), offset_s=0.300).conp.f1 == pytest.approx(1.0)
    # COn at +-100 ms still holds at 80 ms but not at 150 ms
    assert score_vocals(ref, shifted(ref, dt=0.080)).con100.f1 == pytest.approx(1.0)
    assert score_vocals(ref, shifted(ref, dt=0.150)).con100.f1 == 0.0


def test_delete_k_percent_recall():
    ref = vocal_track()
    for k in (0.1, 0.25, 0.5):
        rng = random.Random(7)
        keep = Track(part="vocals", notes=[n for n in ref.notes if rng.random() >= k])
        s = score_vocals(ref, keep)
        pitched = lambda ns: sum(NoteFlag.PITCHLESS not in n.flags for n in ns)
        assert s.conp.recall == pytest.approx(pitched(keep.notes) / pitched(ref.notes))
        assert s.con100.recall == pytest.approx(len(keep.notes) / len(ref.notes))
        assert s.conp.precision == pytest.approx(1.0)


def test_pitchless_agreement_detects_flag_flip():
    ref = vocal_track(100)
    flipped = Track(part="vocals", notes=[
        Note(n.onset, n.offset, n.pitch,
             flags=() if NoteFlag.PITCHLESS in n.flags else (NoteFlag.PITCHLESS,))
        for n in ref.notes
    ])  # fmt: skip
    assert score_vocals(ref, flipped).pitchless_agreement == 0.0


def test_phrase_f1_window_250ms():
    ref = vocal_track()
    assert score_vocals(ref, shifted(ref, dt=0.2)).phrase_f1.f1 == pytest.approx(1.0)
    assert score_vocals(ref, shifted(ref, dt=0.3)).phrase_f1.f1 == 0.0


def test_word_onset_error_and_alignment_share():
    ref = vocal_track(100)
    s = score_vocals(ref, shifted(ref, dt=0.1))
    assert s.word_mean_abs_err_s == pytest.approx(0.1, abs=1e-6)
    assert s.word_share_within == pytest.approx(1.0)
    s = score_vocals(ref, shifted(ref, dt=0.4))
    assert s.word_share_within == 0.0
    # dropped words lower the aligned share instead of improving the mean
    half = Track(part="vocals", lyrics=ref.lyrics[::2])
    s = score_vocals(ref, half)
    assert 0.2 < s.words_aligned_share < 0.8


def test_lyric_words_joins_syllables_and_strips_markup():
    ls = [Lyric(0.0, "Hel-"), Lyric(0.5, "lo,"), Lyric(1.0, "+"), Lyric(1.5, "Dar=") ,
          Lyric(2.0, "kness^"), Lyric(3.0, "[lighting]"), Lyric(3.5, "Go!$")]  # fmt: skip
    assert lyric_words(ls) == [(0.0, "hello"), (1.5, "darkness"), (3.5, "go")]


# ── sustains ────────────────────────────────────────────────────────────────────


def fret_notes(n: int = 200) -> list[Note]:
    out, t = [], 1.0
    for i in range(n):
        sus = 0.5 if i % 3 == 0 else 0.0
        out.append(Note(onset=t, offset=t + sus, lane=i % 5))
        t += 1.0
    return out


def beats(sec: float) -> float:  # 120 bpm
    return sec * 2.0


def test_canonicalise_rules():
    ns = [
        Note(0.0, 0.05, lane=0),  # < 100 ms: tap
        Note(1.0, 1.5, lane=1),  # long: kept
        Note(2.0, 2.5, lane=2),  # next onset at 2.52: trimmed to 2.48, still >= 100 ms
        Note(2.52, 2.52, lane=3),
        Note(3.0, 3.12, lane=0),  # next at 3.13: end 3.09 < 100 ms -> tap
        Note(3.13, 3.13, lane=1),
    ]
    c = canonicalise_sustains(ns)
    ends = [round(n.offset - n.onset, 3) for n in c]
    assert ends == [0.0, 0.5, 0.48, 0.0, 0.0, 0.0]


def test_sustain_identity_and_empty():
    ref = fret_notes()
    s = score_sustains(ref, ref, beats)
    assert s.tap_f1.f1 == pytest.approx(1.0)
    assert s.length_within == pytest.approx(1.0) and s.iou == pytest.approx(1.0)
    none = [Note(n.onset, n.onset, lane=n.lane) for n in ref]
    s = score_sustains(ref, none, beats)
    assert s.tap_f1.f1 == 0.0 and s.tap_f1.recall == 0.0
    assert s.length_n == 0 and s.iou is None
    s = score_sustains(none, none, beats)
    assert s.tap_f1.f1 is None  # no sustains anywhere: undefined, not 1.0
    s = score_sustains(ref, [], beats)
    assert s.tap_f1.f1 == 0.0


def test_sustain_length_within_sixteenth_and_iou():
    ref = fret_notes()
    sixteenth = 0.125  # 0.25 beat at 120 bpm
    near = [Note(n.onset, n.offset + (0.10 if n.offset > n.onset else 0), lane=n.lane) for n in ref]
    far = [Note(n.onset, n.offset + (0.20 if n.offset > n.onset else 0), lane=n.lane) for n in ref]
    assert 0.10 < sixteenth
    assert score_sustains(ref, near, beats).length_within == pytest.approx(1.0)
    assert score_sustains(ref, far, beats).length_within == 0.0
    s = score_sustains(ref, far, beats)
    assert s.iou == pytest.approx(0.5 / 0.7, abs=1e-6)


def test_sustain_offset_correction_and_onset_f1_unaffected():
    ref = fret_notes()
    pred = [Note(n.onset + 0.2, n.offset + 0.2, lane=n.lane) for n in ref]
    assert score_sustains(ref, pred, beats, offset_s=0.2).tap_f1.f1 == pytest.approx(1.0)
    trimmed = [Note(n.onset, n.onset, lane=n.lane) for n in ref]
    fm = five_fret_metrics(ref, trimmed)
    assert fm.onset[0.05].f1 == pytest.approx(1.0)  # onset F1 unchanged by sustain loss
    assert score_sustains(ref, trimmed, beats).tap_f1.f1 == 0.0


# ── five-fret (keys) metrics ────────────────────────────────────────────────────


def test_five_fret_identity_and_lane_swap():
    ref = [Note(1.0 + 0.5 * i, 1.0 + 0.5 * i, lane=i % 5) for i in range(200)]
    fm = five_fret_metrics(ref, ref)
    assert fm.lane_accuracy == pytest.approx(1.0)
    assert fm.lane_f1.f1 == pytest.approx(1.0)
    assert fm.onset[0.025].f1 == pytest.approx(1.0)
    assert fm.chord_agreement == pytest.approx(1.0)
    assert fm.direction_agreement == pytest.approx(1.0)
    swap = [Note(n.onset, n.offset, lane=(n.lane + 1) % 5 if i % 4 == 0 else n.lane)
            for i, n in enumerate(ref)]  # fmt: skip
    fm = five_fret_metrics(ref, swap)
    assert fm.onset[0.05].f1 == pytest.approx(1.0)  # onset F1 exactly unchanged
    assert fm.lane_accuracy == pytest.approx(0.75, abs=0.02)
    assert fm.lane_f1.f1 == pytest.approx(0.75, abs=0.02)


def test_five_fret_empty():
    ref = [Note(1.0 + 0.5 * i, 1.0 + 0.5 * i, lane=i % 5) for i in range(20)]
    fm = five_fret_metrics(ref, [])
    assert fm.onset[0.05].recall == 0.0 and fm.onset[0.05].precision is None


# ── readers ─────────────────────────────────────────────────────────────────────


def _mid_with_vocals_and_keys(path: Path) -> None:
    mf = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
    mf.tracks.append(tempo)
    v = mido.MidiTrack()
    v.append(mido.MetaMessage("track_name", name="PART VOCALS", time=0))
    v.append(mido.Message("note_on", note=105, velocity=100, time=0))
    for pitch, txt in [(60, "Hel-"), (62, "lo"), (64, "yeah#")]:
        v.append(mido.MetaMessage("lyrics", text=txt, time=0))
        v.append(mido.Message("note_on", note=pitch, velocity=100, time=0))
        v.append(mido.Message("note_off", note=pitch, velocity=0, time=240))
        v.append(mido.MetaMessage("text", text="[lighting (x)]", time=0))
    v.append(mido.Message("note_off", note=105, velocity=0, time=0))
    mf.tracks.append(v)
    k = mido.MidiTrack()
    k.append(mido.MetaMessage("track_name", name="PART KEYS", time=0))
    for lane_note in (96, 98, 100):
        k.append(mido.Message("note_on", note=lane_note, velocity=100, time=0))
        k.append(mido.Message("note_off", note=lane_note, velocity=0, time=480))
    mf.tracks.append(k)
    mf.save(str(path))


def test_read_vocals_and_keys_from_mid(tmp_path):
    _mid_with_vocals_and_keys(tmp_path / "notes.mid")
    v = read_chart_vocals(tmp_path).track
    assert [(round(n.onset, 3), n.pitch) for n in v.notes] == [(0.0, 60), (0.25, 62), (0.5, 64)]
    assert [l.text for l in v.lyrics] == ["Hel-", "lo", "yeah#"]
    assert NoteFlag.PITCHLESS in v.notes[2].flags and NoteFlag.PITCHLESS not in v.notes[0].flags
    assert len(v.spans) == 1 and v.spans[0].kind == SpanKind.PHRASE
    keys = read_chart_part(tmp_path, "keys").track
    assert [n.lane for n in keys.notes] == [0, 2, 4]
    assert read_beat_fn(tmp_path)(1.0) == pytest.approx(2.0)


def test_read_vocals_from_chart(tmp_path):
    (tmp_path / "notes.chart").write_text(
        "[Song]\n{\n  Resolution = 192\n}\n[SyncTrack]\n{\n  0 = B 120000\n}\n[Events]\n{\n"
        "  0 = E phrase_start\n  0 = E lyric Hel-\n  96 = E lyric lo\n  192 = E phrase_end\n}\n",
        encoding="utf-8",
    )
    v = read_chart_vocals(tmp_path).track
    assert [(l.text, round(l.time, 3)) for l in v.lyrics] == [("Hel-", 0.0), ("lo", 0.25)]
    assert len(v.spans) == 1 and v.spans[0].end == pytest.approx(0.5)
    assert v.notes == []
    assert read_beat_fn(tmp_path)(0.5) == pytest.approx(1.0)


# ── real Tier 1 charts ──────────────────────────────────────────────────────────

LIB = Path(r"M:\_Organized\Songs")
REAL = [
    "3 Doors Down - Here Without You",
    "3 Doors Down - It's Not My Time",
    "30 Seconds to Mars - Attack",
]


@pytest.mark.parametrize("name", REAL)
def test_real_tier1_vocals_lyric_counts_match_file(name):
    folder = LIB / name
    if not (folder / "notes.mid").is_file():
        pytest.skip(f"Tier 1 chart not available locally: {folder}")
    mf = mido.MidiFile(str(folder / "notes.mid"), clip=True)
    raw = 0
    for tr in mf.tracks:
        if any(m.type == "track_name" and m.name.strip().upper() == "PART VOCALS" for m in tr):
            raw = sum(
                1
                for m in tr
                if m.type == "lyrics" or (m.type == "text" and not m.text.startswith("["))
            )
    assert raw > 50, "chart has a vocals part with lyrics"
    ref = read_chart_vocals(folder).track
    assert len(ref.lyrics) == raw
    assert len(ref.notes) > 50 and len(ref.spans) > 5
    s = score_vocals(ref, ref)
    assert s.conp.f1 == pytest.approx(1.0) and s.words_aligned_share == pytest.approx(1.0)
    # PART KEYS reads where present
    try:
        keys = read_chart_part(folder, "keys").track
    except FileNotFoundError:
        return
    if keys.notes:
        assert five_fret_metrics(keys.notes, keys.notes).lane_accuracy == pytest.approx(1.0)
        c = canonicalise_sustains(keys.notes)
        assert len(c) == len(keys.notes)
