"""S4c: priors, slice fallback, profiles, gameplay facts, stem activity, resumable pool."""

import numpy as np
import pandas as pd
import pytest

from t2.charts.chart_reader import read_chart_file
from t2.style import bins, gameplay, priors, stem_activity
from t2.style.s4c_common import resumable_map

RES = 192


def corpus(n_rock=40, n_metal=5):
    """n_rock + n_metal tier 1 train songs (guitar Expert), plus one test song that must not count."""
    songs, rows = [], []
    for i in range(n_rock + n_metal + 1):
        metal = n_rock <= i < n_rock + n_metal
        test = i == n_rock + n_metal
        sid = f"s{i:03d}"
        songs.append(
            {
                "id": sid,
                "tier": 1,
                "split": "test" if test else "train",
                "genre": "metal" if metal else "rock",
                "charter": "solo" if i < 31 else "other",
            }
        )
        rows.append({"id": sid, "part": "_song", "difficulty": "none", "bpm_median": 130.0})
        rows.append(
            {
                "id": sid,
                "part": "guitar",
                "difficulty": "expert",
                "duration_s": 120.0,
                "density_per_s": 99.0 if test else 4.0 if metal else 2.0,
                "chord_rate": 0.9 if i < 31 else 0.1,
                "sp_count": 6.0,
            }
        )
    return pd.DataFrame(rows), songs


def gate_for(songs, status="screened"):
    return pd.DataFrame(
        [{"id": s["id"], "instrument": "guitar", "status": status, "fails": ""} for s in songs]
    )


def build(features, songs, gate):
    sections = pd.DataFrame(columns=["id", "part", "difficulty", "section_idx", "density_per_s"])
    return priors.build_priors(features, sections, songs, {}, {}, gate, bins.load_bins())


def test_thin_slice_falls_back_to_pooled_with_a_note():
    features, songs = corpus()
    out = build(features, songs, gate_for(songs))
    entry = out["parts"]["guitar"]["expert"]
    assert entry["pooled"]["n_songs"] == 45  # the test-split song is not in it
    assert entry["pooled"]["features"]["density_per_s"][0] == 45
    assert entry["slices"]["genre=metal"] == {"n_songs": 5, "fallback": "pooled_tier1"}
    assert entry["slices"]["genre=rock"]["features"]["density_per_s"][4] == 2.0
    thin = priors.lookup(entry, "density_per_s", genre="metal")
    assert thin["slice"] == "pooled_tier1" and "genre=metal has 5 songs" in thin["note"]
    assert thin["stats"] == entry["pooled"]["features"]["density_per_s"]
    full = priors.lookup(entry, "density_per_s", genre="rock")
    assert full["slice"] == "genre=rock" and "note" not in full
    unseen = priors.lookup(entry, "density_per_s", tempo="ge160")
    assert unseen["slice"] == "pooled_tier1" and "0 songs" in unseen["note"]


def test_thin_section_energy_slice_falls_back_with_a_note():
    features, songs = corpus()
    sections = pd.DataFrame(
        [
            {"id": s["id"], "part": "guitar", "difficulty": "expert", "section_idx": 0,
             "density_per_s": 3.0}
            for s in songs
        ]
    )  # fmt: skip
    activity = {
        s["id"]: {
            "parts": {"guitar": {"active_share": 0.9, "section_db": {"0": 5.0 if i < 3 else 0.0}}}
        }
        for i, s in enumerate(songs)
    }
    out = priors.build_priors(
        features, sections, songs, activity, {}, gate_for(songs), bins.load_bins()
    )
    entry = out["section_density"]["guitar"]["expert"]
    thin = priors.lookup(entry, "density_per_s", section_energy="loud")
    assert thin["slice"] == "pooled_tier1" and "section_energy=loud has 3 songs" in thin["note"]
    full = priors.lookup(entry, "density_per_s", section_energy="normal")
    assert full["slice"] == "section_energy=normal" and "note" not in full
    with pytest.raises(ValueError, match="unknown prior dimension"):
        priors.lookup(entry, "density_per_s", energy="loud")


def test_only_gate_passed_charts_feed_priors_and_the_preview_says_so():
    features, songs = corpus()
    gate = gate_for(songs)
    gate.loc[gate.id == "s000", "status"] = "rejected"
    gate.loc[gate.id == "s000", "fails"] = "sync_refused[x];drift_jump"
    out = build(features, songs, gate)
    assert out["parts"]["guitar"]["expert"]["pooled"]["n_songs"] == 44
    assert out["gate"]["reject_reasons"] == {"drift_jump": 1, "sync_refused": 1}
    assert "NOT APPLIED" in build(features, songs, None)["gate"]


def test_profiles_need_thirty_charts_and_name_the_separating_features():
    features, songs = corpus()
    out = priors.build_profiles(features, songs, gate_for(songs))
    assert set(out["charters"]) == {"solo"}  # "other" has 15 charts
    top = out["charters"]["solo"]["top_features"]
    assert top[0]["feature"] == "chord_rate" and top[0]["delta"] == 1.0
    assert len(top) <= 5


def test_cliffs_delta():
    assert priors.cliffs_delta(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert priors.cliffs_delta(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0


def test_gameplay_facts(tmp_path):
    bar = RES * 4
    text = "\n".join(
        [
            f"[Song]\n{{\n  Resolution = {RES}\n}}",
            "[SyncTrack]\n{\n  0 = TS 4\n  0 = B 120000\n}",
            f'[Events]\n{{\n  0 = E "section Intro"\n  {bar * 4} = E "section Verse"\n}}',
            "[ExpertSingle]\n{",
            # one phrase from a bar line, its last note sustained; one starting on beat 2
            f"  {bar} = S 2 {bar}",
            f"  {bar} = N 0 0",
            f"  {bar + RES} = N 1 {RES}",
            f"  {bar * 6 + RES} = S 2 {RES * 2}",
            f"  {bar * 6 + RES} = N 2 0",
            f"  {bar * 8} = N 2 0",
            "}",
            "[ExpertDrums]\n{",
            f"  0 = S 2 {bar}",
            "  0 = N 0 0",
            f"  {bar * 2} = S 64 {bar}",
            f"  {bar * 2} = N 1 0",
            f"  {bar * 6} = S 64 {bar}",
            f"  {bar * 6} = N 1 0",
            "}",
        ]
    )
    path = tmp_path / "notes.chart"
    path.write_text(text, encoding="utf-8")
    facts = gameplay.chart_facts(read_chart_file(path))
    g, d = facts["parts"]["guitar"], facts["parts"]["drums"]
    assert g["sp_len_beats"] == 3.0 and g["sp_gap_beats"] == 17.0
    assert g["sp_on_downbeat_share"] == 0.5
    assert g["sp_ends_on_sustain_share"] == 0.5
    assert d["fill_len_beats"] == pytest.approx(4.0, abs=0.01)  # .chart fills end a tick late
    assert d["fill_spacing_beats"] == 16.0
    assert d["fill_gap_beats"] == pytest.approx(12.0, abs=0.01)
    assert d["fill_after_sp_beats"] == 12.0 and d["fill_overlaps_sp_share"] == 0.0
    assert facts["song"]["section_count"] == 2.0
    assert facts["song"]["section_min_beats"] == 16.0


def test_rms_activity_share_and_section_energy():
    rms = np.r_[np.full(50, 0.1), np.full(50, 0.4), np.zeros(100)]
    share, energy = stem_activity.rms_activity(
        rms, 10.0, (0.0, 19.9), [(0, 0.0, 5.0), (1, 5.0, 10.0), (2, 10.0, 20.0)]
    )
    assert share == pytest.approx(0.5)
    assert energy[1] > 0 > energy[0] and 2 not in energy
    assert stem_activity.rms_activity(np.full(10, 1e-5), 10.0, (0.0, 1.0), []) == (0.0, {})


def test_resumable_map_retries_errors_and_fails_loudly(tmp_path):
    cache = tmp_path / "c.jsonl"
    seen = []

    def fn(job):
        seen.append(job["id"])
        return {"id": job["id"], "error": "boom"} if job["id"] == "b" else {"id": job["id"]}

    jobs = [{"id": "a"}, {"id": "b"}]
    with pytest.raises(RuntimeError, match="1 of 2"):
        resumable_map(jobs, fn, cache)
    cache.write_text(cache.read_text(encoding="utf-8") + '{"id": "cu', encoding="utf-8")
    seen.clear()
    resumable_map(jobs, fn, cache, max_error_share=1.0)
    assert seen == ["b"]


def test_load_gate_reads_the_gate_csv_of_the_current_version_only(tmp_path):
    from t2.gate.batch import write_csv
    from t2.gate.config import GATE_VERSION
    from t2.gate.runner import ROW_FIELDS

    row = dict.fromkeys(ROW_FIELDS, "")
    row.update(id="a", instrument="guitar", status="screened", gate_version=GATE_VERSION)
    path = tmp_path / "gate.csv"
    write_csv([row], path)
    assert priors.passing_pairs(priors.load_gate(path)) == {("a", "guitar")}
    write_csv([{**row, "gate_version": "gate-v0"}], path)
    with pytest.raises(ValueError, match="gate-v0"):
        priors.load_gate(path)


def test_gameplay_reads_the_lead_vocal_without_a_difficulty(tmp_path):
    path = tmp_path / "notes.chart"
    path.write_text(
        f"[Song]\n{{\n  Resolution = {RES}\n}}\n[SyncTrack]\n{{\n  0 = TS 4\n  0 = B 120000\n}}\n"
        f"[ExpertSingle]\n{{\n  0 = S 2 {RES * 4}\n  0 = N 0 {RES}\n}}\n",
        encoding="utf-8",
    )
    chart = read_chart_file(path)
    chart.tracks[0].part, chart.tracks[0].difficulty = "vocals", None
    vocals = gameplay.chart_facts(chart)["parts"]["vocals"]
    assert vocals["sp_len_beats"] == 4.0 and vocals["sp_ends_on_sustain_share"] is None
