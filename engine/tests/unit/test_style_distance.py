"""S6b: the AC-S6 style distance, song specificity and diversity, on synthetic songs only."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from t2.charts.chart_reader import read_chart_file
from t2.style import distance as sd
from t2.style.features import Onset

RES = 192
SEC_PER_TICK = 0.5 / RES  # 120 BPM


def onsets(rows: list[tuple[int, tuple[int, ...], int]]) -> list[Onset]:
    return [Onset(t, t * SEC_PER_TICK, lanes, sus) for t, lanes, sus in rows]


def style(rows, part="guitar") -> dict:
    return {(part, "expert"): sd.track_style(part, onsets(rows), SimpleNamespace(res=RES))}


def song_rows(seed: int, blocks: int = 12) -> list[tuple[int, tuple[int, ...], int]]:
    """A song of 16 s blocks, each with its own step (rest, half, quarter, 8th, 16th) and lane habits."""
    rng = np.random.default_rng(seed)
    out, block = [], 32 * RES
    for b in range(blocks):
        step = [0, 2 * RES, RES, RES // 2, RES // 4][rng.integers(0, 5)]
        if not step:
            continue
        chord_p, sus_p = rng.uniform(0, 0.5), rng.uniform(0, 0.4)
        for t in range(b * block, (b + 1) * block, step):
            lane = int(rng.integers(0, 5))
            lanes = (lane, min(lane + 2, 4)) if rng.random() < chord_p and lane < 4 else (lane,)
            sus = step // 2 if rng.random() < sus_p and step >= RES else 0
            out.append((t, lanes, sus))
    return out


def generic_rows(blocks: int = 12) -> list[tuple[int, tuple[int, ...], int]]:
    return [(t, ((t // (RES // 2)) % 4,), 0) for t in range(0, blocks * 32 * RES, RES // 2)]


@pytest.fixture(scope="module")
def songs():
    ids = [f"s{i}" for i in range(12)]
    official = {s: style(song_rows(i)) for i, s in enumerate(ids)}
    faithful = {s: style(song_rows(i)[::2] + song_rows(i)[1::7]) for i, s in enumerate(ids)}
    generic = {s: style(generic_rows()) for s in ids}
    meta = [sd.Song(s, 120.0, "rock") for s in ids]
    return ids, official, faithful, generic, sd.neighbours(meta)


def test_a_chart_against_itself_is_zero(tmp_path):
    body = [f"{i * RES} = N {i % 5} {RES if i % 3 == 0 else 0}" for i in range(64)]
    body += [f"{i * RES} = N 4 0" for i in range(0, 64, 4)]
    drums = [f"{i * RES // 2} = N {i % 3} 0" for i in range(128)]
    text = "\n".join(
        [
            f"[Song]\n{{\n  Resolution = {RES}\n}}",
            "[SyncTrack]\n{\n  0 = TS 4\n  0 = B 120000\n}",
            "[ExpertSingle]\n{\n  " + "\n  ".join(body) + "\n}",
            "[ExpertDrums]\n{\n  " + "\n  ".join(drums) + "\n}",
        ]
    )
    p = tmp_path / "notes.chart"
    p.write_text(text, encoding="utf-8")
    a, b = sd.chart_styles(read_chart_file(p)), sd.chart_styles(read_chart_file(p))
    assert set(a) == {("guitar", "expert"), ("drums", "expert")}
    assert sd.chart_distance(a, b) == 0.0
    assert all(
        v == 0.0 for v in sd.components(a["guitar", "expert"], b["guitar", "expert"]).values()
    )


def test_components_are_bounded_and_respond_to_what_they_measure():
    base = style(song_rows(3))
    doubled = style(
        [(t, ln, s) for t, ln, s in song_rows(3)] + [(t + 1, ln, s) for t, ln, s in song_rows(3)]
    )
    c = sd.components(base["guitar", "expert"], doubled["guitar", "expert"])
    assert c["density_rate"] == pytest.approx(1.0)  # twice the notes: the cap
    assert c["density_profile"] == pytest.approx(0.0, abs=1e-9)  # same shape over time
    assert all(0.0 <= v <= 1.0 for v in c.values())
    assert sd.chart_distance(base, {}) == 1.0  # a missing track scores 1
    drums = sd.track_style("drums", onsets(song_rows(3)), SimpleNamespace(res=RES))
    assert drums.sustain is None and "sustain" not in sd.components(drums, drums)


def test_a_track_absent_from_both_charts_is_left_out_of_the_mean():
    g = style(song_rows(3))
    requested = [("guitar", "expert"), ("bass", "expert")]
    assert sd.chart_distance(g, g, tracks=requested) == 0.0  # bass is in neither chart
    assert sd.chart_distance(g, {}, tracks=requested) == 1.0  # guitar missing from one chart still scores 1
    with pytest.raises(ValueError):
        sd.chart_distance(g, g, tracks=[("bass", "expert")])


def test_faithful_charts_pass_specificity_and_a_generic_chart_fails(songs):
    _, official, faithful, generic, near = songs
    assert {v["level"] for v in near.values()} == {"tempo+genre"}

    def dist(gen):
        return lambda g, o: sd.chart_distance(gen[g], official[o])

    good = sd.specificity(dist(faithful), near)
    bad = sd.specificity(dist(generic), near)
    assert good["holds"] and good["share_closer"] > 0.5
    assert not bad["holds"]
    assert bad["ci95"][1] >= 0


def test_diversity_flags_the_pasted_pattern(songs):
    ids, official, faithful, generic, _ = songs
    key = ("guitar", "expert")
    off = {s: sd.tokens_of(official[s], key) for s in ids}
    assert sd.diversity({s: sd.tokens_of(faithful[s], key) for s in ids}, off)["holds"]
    bad = sd.diversity({s: sd.tokens_of(generic[s], key) for s in ids}, off)
    assert not bad["holds"] and bad["generated"] == pytest.approx(1.0)


def test_self_bleu_and_bootstrap_known_answers():
    same = sd.self_bleu({"a": list("abcdabcd"), "b": list("abcdabcd")})
    assert same["a"] == pytest.approx(1.0)
    apart = sd.self_bleu({"a": list("aaaaaaaa"), "b": list("bbbbbbbb")})
    assert apart["a"] < 0.2
    mean, lo, hi = sd.bootstrap_ci([1.0] * 10)
    assert (mean, lo, hi) == (1.0, 1.0, 1.0)
    assert sd.improvement([0.5] * 10, [0.3] * 10)["holds"]
    assert not sd.improvement([0.3, 0.5] * 5, [0.5, 0.3] * 5)["holds"]
    assert math.isnan(sd.bootstrap_ci([])[0])


def test_neighbours_widen_when_a_bin_is_thin():
    meta = [sd.Song("a", 90, "metal"), sd.Song("b", 95, "rock"), sd.Song("c", 150, "rock")]
    meta += [sd.Song(f"m{i}", 92, "metal") for i in range(3)]
    near = sd.neighbours(meta)
    assert near["a"]["level"] == "tempo+genre"
    assert near["b"]["level"] == "tempo" and "c" not in near["b"]["others"]
    assert near["c"]["level"] == "all"
