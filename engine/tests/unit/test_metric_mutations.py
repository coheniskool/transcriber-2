"""R5: metric mutation suite (SPEC section 5 table; R4 section 7). Expectations first, scorer second.

Each mutation is applied to the prediction, which starts as a copy of the reference. Random mutations use seeds
20261201 + 0..4 and assert on the mean over the five seeds. Synthetic charts: 120 bpm, 4 minutes, drums about
1,500 gems, guitar about 1,200 gems with chords and sustains. Real-chart rows run on charts named by the
`T2_MUTATION_CHARTS` file (one folder per line: drums and guitar charts that passed the gate) or, failing that,
on the Tier 1 library charts used by R27; they skip, saying so, when the files are absent.
"""

from __future__ import annotations

import itertools
import os
import random
from pathlib import Path

import numpy as np
import pytest

from t2.bench import a2_metrics as a2
from t2.bench.canon import CanonTrack, Gem, canonicalise, from_gems
from t2.bench.eval_v2 import score_part
from t2.schema.events import OPEN, Lyric, Note, NoteFlag, Track

SEEDS = [20261201 + i for i in range(5)]
BEAT = 0.5  # 120 bpm
TOLS = ("25", "50", "100")


# ── synthetic charts ────────────────────────────────────────────────────────────


def drums_chart(seed: int = 7) -> list[Gem]:
    """8th-note grid slots, about half occupied, 1-4 gems per slot: ~1,500 gems in 240 s."""
    rng = random.Random(seed)
    gems = []
    for k in range(960):
        if rng.random() < 0.52:
            t = k * BEAT / 2
            lanes = rng.sample(range(5), rng.choice([1, 2, 3, 3]))
            for ln in lanes:
                gems.append(Gem(t, ln, (rng.random() < 0.5) if ln >= 2 else None))
    return gems


def guitar_chart(seed: int = 8) -> list[Gem]:
    """16th grid, ~1,200 gems with chords, sustains and the odd open note."""
    rng = random.Random(seed)
    gems, k = [], 0
    while len(gems) < 1200:
        k += rng.choice([1, 2, 2, 3, 4])
        t = k * BEAT / 4
        if rng.random() < 0.04:
            gems.append(Gem(t, OPEN, None, t + 0.0))
            continue
        lanes = rng.sample(range(5), rng.choice([1, 1, 1, 2]))
        sus = t + rng.uniform(0.3, 0.9) if rng.random() < 0.25 else t
        for ln in lanes:
            gems.append(Gem(t, ln, None, sus))
    return gems


def aperiodic_chart(seed: int = 9) -> list[Gem]:
    rng = random.Random(seed)
    t, gems = 1.0, []
    while t < 240:
        gems.append(Gem(t, 0))
        t += rng.uniform(0.3, 0.7)
    return gems


def tr(part: str, gems: list[Gem]) -> CanonTrack:
    return from_gems(part, gems)


def moved(g: Gem, dt: float = 0.0, lane: int | None = None, cymbal="keep") -> Gem:
    end = None if g.end is None else g.end + dt
    return Gem(
        g.time + dt, g.lane if lane is None else lane, g.cymbal if cymbal == "keep" else cymbal, end
    )


def f1(res: dict, tol: str = "50", key: str = "onset") -> float:
    return res[key][tol]["f1"]


def drums() -> tuple[list[Gem], CanonTrack]:
    g = drums_chart()
    return g, tr("drums", g)


def guitar() -> tuple[list[Gem], CanonTrack]:
    g = guitar_chart()
    return g, tr("guitar", g)


def beat_of(sec: float) -> float:
    return sec / BEAT


# ── identity and empty ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("which", ["drums", "guitar"])
def test_identity_is_perfect_on_every_metric(which):
    g, ref = drums() if which == "drums" else guitar()
    res = score_part(ref, tr(which, g), 0.0, beat_of=beat_of)
    for tol in TOLS:
        assert f1(res, tol) == 1.0 and f1(res, tol, "lane_correct") == 1.0
        assert res["onset"][tol]["p"] == 1.0 and res["onset"][tol]["r"] == 1.0
    assert res["timing"]["median_abs_ms"] == 0 and res["timing"]["p90_abs_ms"] == 0
    assert res["timing"]["bias_ms"] == 0
    assert res["lane_accuracy"]["value"] == 1.0
    assert all(c["f1"] == 1.0 for c in res["per_lane"].values())
    assert res["f1_at_0"] == 1.0 and res["searched"]["f1"] == 1.0
    assert res["searched"]["gain"] == 0.0 and res["searched"]["offset_s"] == 0.0
    if which == "guitar":
        assert res["direction"]["agreement"] == 1.0
        assert res["chord"]["agreement"] == 1.0
        assert res["sustain"]["tap_f1"]["f1"] == 1.0
        assert res["sustain"]["length_within"] == 1.0 and res["sustain"]["iou"] == pytest.approx(
            1.0
        )
    else:
        assert all(c["f1"] == 1.0 for c in res["ktsc"].values())
        assert res["tom_cymbal"]["accuracy"] == 1.0


def test_identity_vocals_is_perfect():
    t = vocals()
    s = a2.score_vocals(t, vocals())
    assert s.conp.f1 == s.conp_folded.f1 == s.con100.f1 == 1.0
    assert (
        s.pitchless_agreement == 1.0
        and s.word_mean_abs_err_s == 0.0
        and s.words_aligned_share == 1.0
    )


def test_empty_prediction():
    _g, ref = drums()
    res = score_part(ref, tr("drums", []), 0.0)
    for tol in TOLS:
        assert res["onset"][tol]["f1"] == 0.0 and res["onset"][tol]["r"] == 0.0
        assert res["onset"][tol]["p"] is None
    assert res["timing"]["median_abs_ms"] is None


def test_empty_reference_is_not_scored():
    res = score_part(tr("drums", []), tr("drums", [Gem(1.0, 0)]), 0.0)
    assert res["scored"] is False


def test_offset_unavailable_keeps_secondary_columns_only():
    g, ref = drums()
    res = score_part(ref, tr("drums", g), None)
    assert res["onset"] is None and "offset_unavailable" in res["flags"]
    assert res["f1_at_0"] == 1.0 and res["searched"]["f1"] == 1.0


# ── global shift ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shift_ms", [15, 30, 60, 100, 150])
def test_global_shift_aperiodic_is_a_step_at_each_tolerance(shift_ms):
    g = aperiodic_chart()
    ref, pred = tr("guitar", g), tr("guitar", [moved(x, shift_ms / 1000) for x in g])
    res = score_part(ref, pred, 0.0)
    for tol in (25, 50, 100):
        want = 1.0 if shift_ms <= tol else 0.0
        assert f1(res, str(tol)) == want, (shift_ms, tol)
    if shift_ms <= 100:
        assert res["timing"]["median_abs_ms"] == pytest.approx(shift_ms, abs=1.0)
        assert res["timing"]["bias_ms"] == pytest.approx(shift_ms, abs=1.0)  # late prediction


@pytest.mark.parametrize("shift_ms", [15, 30, 60, 100, 150])
def test_shift_is_hidden_by_the_searched_offset(shift_ms):
    g = aperiodic_chart()
    res = score_part(tr("guitar", g), tr("guitar", [moved(x, shift_ms / 1000) for x in g]), 0.0)
    assert res["searched"]["f1"] == 1.0
    assert res["searched"]["offset_s"] == pytest.approx(-shift_ms / 1000, abs=0.0051)


@pytest.mark.parametrize("which", ["drums", "guitar"])
def test_shift_with_the_right_independent_offset_scores_one(which):
    g, ref = drums() if which == "drums" else guitar()
    res = score_part(ref, tr(which, [moved(x, 0.040) for x in g]), 0.040)
    assert f1(res, "25") == 1.0 and res["timing"]["median_abs_ms"] < 1e-6


# ── drift, jitter ───────────────────────────────────────────────────────────────


def _mean_over_seeds(fn):
    return float(np.mean([fn(s) for s in SEEDS]))


def test_linear_drift_monotone_in_rate():
    """Asserted on the aperiodic chart. Drift is deterministic, so the F1 curve is strictly non-increasing
    until the chance floor (by 0.1% a 240 s song has drifted 240 ms; beyond it a note re-matches a neighbour by
    coincidence, ~0.4 at +-100 ms), and the matched-pair timing error is censored at the tolerance. So: strict
    below the floor, and no more than 0.05 above the previous dose beyond it (finding in R5.md)."""
    g = aperiodic_chart()
    ref = tr("guitar", g)
    prev = None
    for r in (0.0, 0.0005, 0.001, 0.005, 0.01, 0.02):
        res = score_part(ref, tr("guitar", [moved(x, x.time * r) for x in g]), 0.0)
        cur = {t: f1(res, t) for t in TOLS}
        assert cur["25"] <= cur["50"] <= cur["100"]
        if prev is not None:
            slack = 0.0 if r <= 0.001 else 0.05
            assert all(cur[t] <= prev[t] + slack + 1e-12 for t in TOLS), (r, cur, prev)
        prev = cur
    assert prev["25"] < 0.2


def test_jitter_monotone_and_timing_error_tracks_sigma():
    g, ref = drums()
    curve: dict[int, dict[str, float]] = {}
    med10 = None
    for sigma in (10, 20, 30, 50):

        def run(seed, sigma=sigma):
            rng = random.Random(seed)
            pred = tr("drums", [moved(x, rng.gauss(0, sigma / 1000)) for x in g])
            r = score_part(ref, pred, 0.0)
            return f1(r, "25"), f1(r, "50"), r["timing"]["median_abs_ms"]

        rows = [run(s) for s in SEEDS]
        curve[sigma] = {"25": np.mean([r[0] for r in rows]), "50": np.mean([r[1] for r in rows])}
        if sigma == 10:
            med10 = float(np.mean([r[2] for r in rows]))
    sig = sorted(curve)
    for a, b in itertools.pairwise(sig):
        assert curve[b]["25"] <= curve[a]["25"] + 0.005
        assert curve[b]["50"] <= curve[a]["50"] + 0.005
    assert med10 == pytest.approx(0.674 * 10, rel=0.15)


# ── deletion, insertion ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
@pytest.mark.parametrize("which", ["drums", "guitar"])
def test_delete_random_gems(which, k):
    g, ref = drums() if which == "drums" else guitar()

    def run(seed):
        rng = random.Random(seed)
        r = score_part(ref, tr(which, [x for x in g if rng.random() >= k]), 0.0)
        return r["onset"]["50"]["r"], r["onset"]["50"]["p"]

    rec, prec = (np.mean(c) for c in zip(*[run(s) for s in SEEDS], strict=True))
    assert rec == pytest.approx(1 - k, abs=0.02) and prec == 1.0


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
@pytest.mark.parametrize("which", ["drums", "guitar"])
def test_deleted_section(which, k):
    g, ref = drums() if which == "drums" else guitar()
    lo = 60.0
    hi = lo + 240 * k
    kept = [x for x in g if not lo <= x.time < hi]
    r = score_part(ref, tr(which, kept), 0.0)
    share = sum(lo <= x.time < hi for x in g) / len(g)
    assert r["onset"]["50"]["r"] == pytest.approx(1 - share, abs=0.005)
    assert r["onset"]["50"]["p"] == 1.0 and r["lane_accuracy"]["value"] == 1.0


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
def test_insert_gems_far_from_the_reference(k):
    g, ref = drums()
    n_ins = round(k * len(g))

    def run(seed):
        rng = random.Random(seed)
        extra = [
            Gem(rng.randrange(0, 960) * BEAT / 2 + BEAT / 4, rng.randrange(5), None)
            for _ in range(n_ins)
        ]  # 16th positions between occupied 8ths: >= 125 ms (> 2 x 50 ms) from any reference gem
        r = score_part(
            ref,
            tr(
                "drums",
                g
                + [Gem(x.time, x.lane, rng.random() < 0.5 if x.lane >= 2 else None) for x in extra],
            ),
            0.0,
        )
        return r["onset"]["50"]["p"], r["onset"]["50"]["r"]

    prec, rec = (np.mean(c) for c in zip(*[run(s) for s in SEEDS], strict=True))
    assert prec == pytest.approx(1 / (1 + k), abs=0.02) and rec == 1.0


# ── lanes ───────────────────────────────────────────────────────────────────────


def _swap_lanes(g: list[Gem], k: float, seed: int, lanes: list[int]) -> list[Gem]:
    rng = random.Random(seed)
    by_t: dict[float, set[int]] = {}
    for x in g:
        by_t.setdefault(x.time, set()).add(x.lane)
    out = []
    for x in g:
        if rng.random() < k:
            free = [ln for ln in lanes if ln != x.lane and ln not in by_t[x.time]]
            if free:
                new = rng.choice(free)
                by_t[x.time].discard(x.lane)
                by_t[x.time].add(new)
                x = moved(x, lane=new)
        out.append(x)
    return out


def _wrong_share(ref: list[Gem], pred: list[Gem]) -> float:
    """Share of predicted gems whose (time, lane) is not in the reference: swaps inside a chord can cancel."""
    have = {(round(x.time, 6), x.lane) for x in ref}
    return sum((round(x.time, 6), x.lane) not in have for x in pred) / len(pred)


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
@pytest.mark.parametrize("which", ["drums", "guitar"])
def test_lane_swap_moves_lane_metrics_not_onset_f1(which, k):
    g, ref = drums() if which == "drums" else guitar()
    lanes = [0, 1, 2, 3, 4]
    base = score_part(ref, tr(which, g), 0.0)
    runs = []
    for s in SEEDS:
        sw = _swap_lanes(g, k, s, lanes)
        runs.append((score_part(ref, tr(which, sw), 0.0), _wrong_share(g, sw)))
    for res, frac in runs:
        assert f1(res, "50") == 1.0 and f1(res, "100") == 1.0  # onset F1 exactly unchanged
        assert res["lane_accuracy"]["value"] == pytest.approx(1 - frac, abs=0.02)
        assert f1(res, "50", "lane_correct") == pytest.approx(1 - frac, abs=0.02)
    mean_frac = np.mean([fr for _, fr in runs])
    assert (
        0.7 * k <= mean_frac <= k + 0.03
    )  # chords leave no free lane for some swaps, so the dose is a ceiling
    if which == "guitar":
        for res, _ in runs:
            assert res["chord"]["agreement"] == base["chord"]["agreement"] == 1.0
            assert res["direction"]["agreement"] <= base["direction"]["agreement"]


def test_lane_swap_direction_is_non_increasing_in_dose():
    g, ref = guitar()
    prev = 1.0
    for k in (0.10, 0.25, 0.50):
        d = np.mean(
            [
                score_part(ref, tr("guitar", _swap_lanes(g, k, s, [0, 1, 2, 3, 4])), 0.0)[
                    "direction"
                ]["agreement"]
                for s in SEEDS
            ]
        )
        assert d <= prev + 0.005
        prev = d


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
def test_cymbal_tom_flip(k):
    g, ref = drums()
    base = score_part(ref, tr("drums", g), 0.0)
    accs = []
    for s in SEEDS:
        rng = random.Random(s)
        pred = [
            moved(x, cymbal=(not x.cymbal)) if x.lane >= 2 and rng.random() < k else x for x in g
        ]
        res = score_part(ref, tr("drums", pred), 0.0)
        accs.append(res["tom_cymbal"]["accuracy"])
        assert f1(res, "50") == f1(base, "50") and f1(res, "50", "lane_correct") == 1.0
    assert np.mean(accs) == pytest.approx(1 - k, abs=0.02)


# ── vocals, sustains ────────────────────────────────────────────────────────────


def vocals(n: int = 300, seed: int = 3) -> Track:
    rng = random.Random(seed)
    t, notes, lyrics = 1.0, [], []
    words = ["hel-", "lo", "dark", "ness", "my", "old", "friend", "sing#", "a", "song^"]
    for i in range(n):
        dur = rng.uniform(0.15, 0.6)
        txt = words[i % len(words)]
        flags = (NoteFlag.PITCHLESS,) if txt.endswith(("#", "^")) else ()
        notes.append(Note(onset=t, offset=t + dur, pitch=rng.randint(48, 72), flags=flags))
        lyrics.append(Lyric(time=t, text=txt, end=t + dur))
        t += dur + rng.uniform(0.2, 0.5)
    return Track(part="vocals", notes=notes, lyrics=lyrics)


@pytest.mark.parametrize("k", [0.10, 0.25, 0.50])
def test_vocal_octave_shift(k):
    ref = vocals()
    pitched = [n for n in ref.notes if NoteFlag.PITCHLESS not in n.flags]
    conp, folded = [], []
    for s in SEEDS:
        rng = random.Random(s)
        notes = [
            Note(
                n.onset,
                n.offset,
                None if n.pitch is None else n.pitch + (12 if rng.random() < k else 0),
                flags=n.flags,
            )
            for n in ref.notes
        ]
        sc = a2.score_vocals(ref, Track(part="vocals", notes=notes, lyrics=ref.lyrics))
        conp.append(sc.conp.f1)
        folded.append(sc.conp_folded.f1)
    assert pitched and np.mean(conp) == pytest.approx(1 - k, abs=0.02)
    assert all(f == 1.0 for f in folded)


def test_sustains_trimmed_to_zero():
    g, ref = guitar()
    pred = tr("guitar", [Gem(x.time, x.lane, None, x.time) for x in g])
    res = score_part(ref, pred, 0.0, beat_of=beat_of)
    assert res["sustain"]["tap_f1"]["recall"] == 0.0 and res["sustain"]["tap_f1"]["f1"] == 0.0
    assert f1(res, "50") == 1.0


# ── other song, invariance ──────────────────────────────────────────────────────


def test_other_song_scores_low_but_not_zero():
    rng = random.Random(5)
    a = [Gem(k * 0.25, rng.randrange(5)) for k in range(960) if rng.random() < 0.5]
    b = [Gem(k * 0.2, rng.randrange(5)) for k in range(1200) if rng.random() < 0.5]  # 150 bpm
    same = score_part(tr("guitar", a), tr("guitar", a), 0.0)
    other = score_part(tr("guitar", a), tr("guitar", b), 0.0)
    assert f1(other) < 0.5 and f1(same) - f1(other) >= 0.4


def test_note_order_does_not_matter():
    g, ref = guitar()
    shuffled = list(g)
    random.Random(1).shuffle(shuffled)
    a = score_part(ref, tr("guitar", g), 0.0, beat_of=beat_of)
    b = score_part(ref, tr("guitar", shuffled), 0.0, beat_of=beat_of)
    assert a == b


def test_chart_and_mid_of_one_chart_score_identically(tmp_path):
    """The R4 section 0.2 invariance: open notes decode the same in both formats, so the scores match."""
    import mido

    from t2.overrides.chart_ref import read_chart_part

    (tmp_path / "m").mkdir()
    (tmp_path / "c").mkdir()
    spec = [(0, 0), (480, 1), (480, 2), (960, OPEN), (1440, 3), (1920, 4), (2400, OPEN)]
    mf = mido.MidiFile(ticks_per_beat=480)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000, time=0)]))
    t = mido.MidiTrack([mido.MetaMessage("track_name", name="PART GUITAR", time=0)])
    t.append(mido.MetaMessage("text", text="[ENHANCED_OPENS]", time=0))
    ev = []
    for tick, lane in spec:
        note = 95 if lane == OPEN else 96 + lane
        ev += [(tick, 1, note), (tick + 10, 0, note)]
    last = 0
    for tick, on, note in sorted(ev, key=lambda e: (e[0], e[1])):
        t.append(mido.Message("note_on", note=note, velocity=100 if on else 0, time=tick - last))
        last = tick
    mf.tracks.append(t)
    mf.save(tmp_path / "m" / "notes.mid")
    body = "".join(f"  {tick} = N {7 if lane == OPEN else lane} 0\n" for tick, lane in spec)
    (tmp_path / "c" / "notes.chart").write_text(
        "[Song]\n{\n  Resolution = 480\n}\n[SyncTrack]\n{\n  0 = B 120000\n}\n[ExpertSingle]\n{\n"
        + body
        + "}\n",
        encoding="utf-8",
    )
    ref_m = canonicalise(read_chart_part(tmp_path / "m", "guitar", raw_sustains=True).track)
    ref_c = canonicalise(read_chart_part(tmp_path / "c", "guitar", raw_sustains=True).track)
    pred = from_gems(
        "guitar", [Gem(g.time + 0.01, g.lane if g.lane != OPEN else 0) for g in ref_c.gems]
    )
    assert score_part(ref_m, pred, 0.01) == score_part(ref_c, pred, 0.01)
    assert [g.lane for g in ref_m.gems].count(OPEN) == 2


def test_leading_silence_trimmed_changes_offset_by_exactly_the_trim():
    from t2.overrides.align import SR, estimate_offset

    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.3, 0.7, 300)) + 1.0
    n = int((t[-1] + 2) * SR)

    def audio(shift_s):
        y = np.zeros(n + SR, dtype=np.float32)
        for x in t + shift_s:
            i = round(x * SR)
            y[i : i + 400] += (rng.normal(0, 1, 400) * np.hanning(400)).astype(np.float32)
        return y

    y = audio(0.040)
    a_full = estimate_offset(list(t), y).offset_s
    trim = int(0.5 * SR)
    a_trim = estimate_offset(list(t), y[trim:]).offset_s
    assert a_full == pytest.approx(
        0.040, abs=0.005
    )  # absolute bias of noise bursts: recorded, not the point
    assert (a_full - a_trim) == pytest.approx(trim / SR, abs=0.001)


# ── real charts ─────────────────────────────────────────────────────────────────

_FALLBACK = [
    "Garbage - Why Do You Love Me",
    "Beastie Boys - No Sleep till Brooklyn",
    "Frank Turner - I Still Believe",
]


def _real_folders() -> list[Path]:
    listing = os.environ.get("T2_MUTATION_CHARTS")
    if listing and Path(listing).is_file():
        return [Path(x.strip()) for x in Path(listing).read_text().splitlines() if x.strip()]
    root = Path("M:/_Organized/Songs")
    return [root / n for n in _FALLBACK if (root / n).is_dir()]


REAL = _real_folders()


@pytest.mark.skipif(
    not REAL, reason="no real charts: set T2_MUTATION_CHARTS or mount M:/_Organized/Songs"
)
@pytest.mark.parametrize("part", ["drums", "guitar"])
def test_real_charts_identity_delete_and_lane_swap(part):
    from t2.overrides.chart_ref import read_chart_part

    for folder in REAL:
        ref = canonicalise(read_chart_part(folder, part, raw_sustains=True).track)  # type: ignore[arg-type]
        if len(ref.gems) < 100:
            continue
        gems = ref.gems
        res = score_part(ref, from_gems(part, gems), 0.0, beat_of=beat_of)
        assert f1(res, "25") == 1.0 and f1(res, "25", "lane_correct") == 1.0
        rng = random.Random(SEEDS[0])
        kept = [x for x in gems if rng.random() >= 0.25]
        r = score_part(ref, from_gems(part, kept), 0.0)
        assert r["onset"]["50"]["r"] == pytest.approx(len(kept) / len(gems), abs=0.01)
        assert r["onset"]["50"]["p"] == 1.0
        lanes = [0, 1, 2, 3, 4]
        sw = _swap_lanes(gems, 0.25, SEEDS[0], lanes)
        frac = _wrong_share(gems, sw)
        rs = score_part(ref, from_gems(part, sw), 0.0)
        assert f1(rs, "50") == 1.0
        assert rs["lane_accuracy"]["value"] == pytest.approx(1 - frac, abs=0.03)


# ── R31a lane diagnostics ───────────────────────────────────────────────────────


def _lane_chart(top: int = 4) -> list[Note]:
    """Single notes and adjacent chords on lanes 0..`top`, uneven shares, a few opens."""
    rng = random.Random(31)
    notes = []
    for k in range(1200):
        t = k * BEAT / 2
        if rng.random() < 0.05:
            notes.append(Note(t, t, lane=OPEN))
            continue
        lane = rng.choices(range(top + 1), weights=range(top + 1, 0, -1))[0]
        notes.append(Note(t, t, lane=lane))
        if lane < top and rng.random() < 0.15:
            notes.append(Note(t, t, lane=lane + 1))
    return notes


def test_lane_stats_identity():
    ref = _lane_chart()
    s = a2.lane_stats(ref, ref)
    for k in ("lane_accuracy", "one_stage", "within_one", "best_shift_accuracy", "open_recall"):
        assert s[k] == 1.0, k
    assert s["spearman"] == pytest.approx(1.0)
    assert (s["best_shift"], s["lane_share_l1"]) == (0, 0.0)
    assert s["lane_lift"] > 0.6


@pytest.mark.parametrize("seed", SEEDS)
def test_lane_permutation_keeps_lift_near_zero(seed):
    ref = _lane_chart()
    lanes = [n.lane for n in ref]
    random.Random(seed).shuffle(lanes)
    pred = [Note(n.onset, n.offset, lane=x) for n, x in zip(ref, lanes, strict=True)]
    s = a2.lane_stats(ref, pred)
    assert abs(s["lane_lift"]) < 0.04
    assert s["lane_accuracy"] > 0.2  # marginals are kept, so chance is not 0
    assert s["lane_share_l1"] == pytest.approx(0.0)
    assert abs(s["spearman"]) < 0.1


def test_constant_shift_lowers_accuracy_not_order():
    ref = _lane_chart(top=3)  # room to shift up without clipping
    pred = [Note(n.onset, n.offset, lane=n.lane if n.lane == OPEN else n.lane + 1) for n in ref]
    s = a2.lane_stats(ref, pred)
    assert s["one_stage"] < 0.1
    assert s["lane_accuracy"] < 0.3
    assert s["spearman"] == pytest.approx(1.0)
    assert (s["best_shift"], s["best_shift_accuracy"]) == (-1, 1.0)
    assert s["within_one"] == 1.0
    assert s["lane_share_l1"] > 0.3
    assert a2.five_fret_metrics(ref, pred).direction_agreement == 1.0


def test_open_recall_and_empty_cases():
    ref = _lane_chart()
    no_open = [n for n in ref if n.lane != OPEN]
    assert a2.lane_stats(ref, no_open)["open_recall"] == 0.0
    assert a2.lane_stats(no_open, no_open)["open_recall"] is None
    empty = a2.lane_stats(ref, [])
    assert all(empty[k] is None for k in a2.LANE_STAT_KEYS if k != "open_recall")


def test_lane_stats_reach_score_part():
    ref = tr("guitar", guitar_chart())
    res = score_part(ref, ref, 0.0)
    assert res["lane_stats"]["one_stage"] == 1.0
    assert res["lane_stats"]["lane_accuracy"] == res["lane_accuracy"]["value"]
