"""S4c: conditional priors (`priors.json`) and charter profiles (`profiles.json`).

Priors: Tier 1, S1 train split, one song one sample (the artist cap is already in the gold set), gate-passed
charts only (AC-S13). Slices are `bins.yaml`'s: each dimension alone and each cross of two. A slice under
`min_songs` songs holds no numbers, only `{"fallback": "pooled_tier1", "n_songs": k}`; `lookup` applies it.

Profiles (AC-S7): every charter with `PROFILE_MIN_CHARTS` or more charts in Tier 1-2, with the 5 features
that most separate that charter's charts from everyone else's (Cliff's delta, train split).
"""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from t2.style import bins

STATS = ("n", "mean", "p10", "p25", "p50", "p75", "p90")
POOLED = "pooled_tier1"
DIFFICULTIES = ("expert", "hard", "medium", "easy", "none")
DIMS = ("tempo", "genre", "stem_activity")
#: `section_density` entries are sliced on this one instead.
SECTION_DIM = "section_energy"
PASSING = ("verified", "screened")
PROFILE_MIN_CHARTS = 30
PROFILE_MIN_VALUES = 10
TOP_FEATURES = 5

_COMMON = [
    "density_per_s", "density_per_beat", "density_peak_to_mean", "grid_4th", "grid_8th",
    "grid_16th", "grid_32nd", "grid_triplet", "grid_other",
]  # fmt: skip
_SP = [
    "sp_count_per_min", "sp_len_beats_mean", "sp_gap_beats_mean", "sp_ends_on_sustain_share",
    "sp_at_section_start_share",
]  # fmt: skip
_RED = [
    "red_kept_share", "red_survive_downbeat", "red_survive_beat", "red_survive_off",
    "red_survive_sustained", "red_survive_unsustained", "red_survive_extreme_lane",
    "red_survive_inner_lane", "red_survive_kick", "red_chord_kept_share",
    "red_chord_stays_chord_share", "red_matched_size_ratio", "red_grid_fine_delta",
]  # fmt: skip
_FRET = [
    "chord_rate", "chord_size2_share", "chord_size3_share", "chord_span_mean", "go_chord_share",
    "lane_share_0", "lane_share_1", "lane_share_2", "lane_share_3", "lane_share_4", "open_share",
    "jump_mean", "jump_ge3_share", "repeat_rate", "lanes_used", "sustain_share",
    "sustain_len_beats_p05", "sustain_len_beats_median", "release_gap_beats_p05",
    "release_gap_beats_median", "strum_share", "hopo_share", "tap_share", "forced_share",
    "solo_time_share",
]  # fmt: skip
_DRUMS = [
    "max_hands", "hands2_share", "lane_hits_share_kick", "lane_hits_share_snare",
    "lane_hits_share_yellow", "lane_hits_share_blue", "lane_hits_share_green",
    "lane_hits_share_orange", "cymbal_share_of_toms_cymbals", "kick_snare_same_tick_share",
    "kick_share", "kick_per_beat", "double_kick_share", "kick_on_beat_share", "kick_16th_share",
    "kick_finer_than_8th_share", "kick_gap_beats_median", "kick_fast_pair_share",
    "disco_hit_share", "fill_count_per_min", "fill_len_beats_mean", "fill_gap_beats_mean",
]  # fmt: skip
_VOCALS = [
    "talkie_share", "slide_share", "pitch_range", "pitch_median", "phrase_len_s_mean",
    "phrase_gap_s_mean", "singing_time_share", "notes_per_phrase",
]  # fmt: skip
#: Chart against audio (S3 3.6), priors only (they depend on the song, not on the charter).
#: `aud_contour_agreement` is left out: templates.yaml `do_not_mine`.
_AUDIO = [
    "aud_recall", "aud_precision", "aud_skipped_strength_pct", "aud_skipped_offbeat_share",
    "aud_skipped_fast_share", "aud_skipped_masked_share", "aud_charted_strength_pct",
    "aud_charted_offbeat_share", "aud_charted_fast_share", "aud_charted_masked_share",
    "aud_density_energy_corr", "aud_density_onset_corr",
]  # fmt: skip


def part_features(part: str, *, audio: bool) -> list[str]:
    """The measured columns that are priors (or profile features) for a part."""
    if part == "drums":
        own = _DRUMS + _SP + _RED
    elif part.startswith(("vocals", "harm")):
        own = _VOCALS + _SP
    else:
        own = _FRET + _SP + _RED
    return _COMMON + own + (_AUDIO if audio else [])


def gate_instrument(part: str) -> str:
    """The gate instrument whose verdict covers a features part."""
    return "vocals" if part.startswith("harm") else part


def load_gate(path: Path) -> pd.DataFrame:
    """S4b's `chart-gate-train.csv` (the `t2 data gate` format), current gate version only."""
    from t2.gate.config import GATE_VERSION

    g = pd.read_csv(path, usecols=["id", "instrument", "status", "fails", "gate_version"])
    if set(g.gate_version) - {GATE_VERSION}:
        raise ValueError(
            f"gate rows are {sorted(set(g.gate_version))}, need {GATE_VERSION}: {path}"
        )
    return g.drop_duplicates(["id", "instrument"], keep="last")


def passing_pairs(gate: pd.DataFrame) -> set[tuple[str, str]]:
    ok = gate[gate.status.isin(PASSING)]
    return set(zip(ok.id, ok.instrument, strict=True))


def prepare(features: pd.DataFrame) -> pd.DataFrame:
    """Track rows with the derived columns the priors use."""
    f = features[features.part != "_song"].copy()
    if "error" in f:
        f = f[f.error.isna()]
    mins = f.duration_s / 60.0
    for src, name in (("sp_count", "sp_count_per_min"), ("fill_count", "fill_count_per_min")):
        f[name] = f[src] / mins if src in f else np.nan
    if "has_cymbal_info" in f:
        f.loc[f.has_cymbal_info != 1, "cymbal_share_of_toms_cymbals"] = np.nan
    return f


def _sig(x: float) -> float:
    return float(f"{x:.4g}")


def summarise(values: Any) -> list[float] | None:
    """`STATS` of the finite values, or None when there are none."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return None
    q = np.percentile(v, (10, 25, 50, 75, 90))
    return [int(v.size), _sig(float(v.mean())), *(_sig(float(x)) for x in q)]


def _block(rows: pd.DataFrame, feats: Sequence[str], min_songs: int) -> dict[str, Any]:
    out = {}
    for name in feats:
        if name not in rows:
            continue
        s = summarise(rows[name].to_numpy(dtype=float, na_value=np.nan))
        if s and s[0] >= min_songs:
            out[name] = s
    return out


def slice_key(**values: str) -> str:
    if unknown := set(values) - {*DIMS, SECTION_DIM}:
        raise ValueError(f"unknown prior dimension {sorted(unknown)}")
    return "&".join(f"{d}={values[d]}" for d in (*DIMS, SECTION_DIM) if d in values)


def sliced(
    rows: pd.DataFrame, feats: Sequence[str], dims: Sequence[str], min_songs: int
) -> dict[str, Any]:
    """Pooled block plus one entry per observed bin and cross of two of `dims` (rows carry them)."""
    pooled: dict[str, Any] = {"n_songs": int(rows.id.nunique()), "features": _block(rows, feats, 1)}
    if pooled["n_songs"] < min_songs:
        pooled["thin"] = True
    slices: dict[str, Any] = {}
    for k in (1, 2):
        for combo in itertools.combinations(dims, k):
            for values, grp in rows.groupby(list(combo), sort=True):
                key = slice_key(**dict(zip(combo, values, strict=True)))
                n = int(grp.id.nunique())
                slices[key] = (
                    {"n_songs": n, "fallback": POOLED}
                    if n < min_songs
                    else {"n_songs": n, "features": _block(grp, feats, min_songs)}
                )
    return {"pooled": pooled, "slices": slices}


def lookup(entry: Mapping[str, Any], feature: str, **values: str) -> dict[str, Any]:
    """The prior for one feature in a `{pooled, slices}` entry: the slice's numbers, else the pooled
    ones with the reason. `values` name at most two of tempo, genre, stem_activity, or section_energy
    alone for a `section_density` entry."""
    key = slice_key(**values)
    got = entry["slices"].get(key) if key else None
    if got and feature in got.get("features", {}):
        return {"stats": got["features"][feature], "slice": key, "n_songs": got["n_songs"]}
    out = {
        "stats": entry["pooled"]["features"].get(feature),
        "slice": POOLED,
        "n_songs": entry["pooled"]["n_songs"],
    }
    if key:
        n = got["n_songs"] if got else 0
        why = "thin slice" if not got or "fallback" in got else "feature thin in slice"
        out["note"] = f"{why}: {key} has {n} songs, using {POOLED}"
    return out


def song_dims(
    features: pd.DataFrame, songs: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]
) -> pd.DataFrame:
    """id -> tempo and genre bin."""
    s = features[features.part == "_song"].set_index("id")
    rows = [
        {
            "id": x["id"],
            "tempo": bins.tempo_bin(s.bpm_median.get(x["id"], math.nan), cfg),
            "genre": bins.genre_family(x["genre"], cfg),
        }
        for x in songs
    ]
    return pd.DataFrame(rows, columns=["id", "tempo", "genre"])


def build_priors(
    features: pd.DataFrame,
    sections: pd.DataFrame,
    songs: Sequence[Mapping[str, Any]],
    activity: Mapping[str, Mapping[str, Any]],
    gameplay: Mapping[str, Mapping[str, Any]],
    gate: pd.DataFrame | None,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """The `priors.json` content. `gate=None` builds an ungated preview and says so (AC-S13)."""
    min_songs = int(cfg["min_songs"])
    train = [s for s in songs if s["tier"] == 1 and s["split"] == "train"]
    ids = {s["id"] for s in train}
    dims = song_dims(features, train, cfg)
    rows = prepare(features)
    rows = rows[rows.id.isin(ids)]
    passed = passing_pairs(gate) if gate is not None else None

    def gated(df: pd.DataFrame) -> pd.DataFrame:
        if passed is None:
            return df
        keep = [(i, gate_instrument(p)) in passed for i, p in zip(df.id, df.part, strict=True)]
        return df[np.asarray(keep, dtype=bool)]

    rows = gated(rows).merge(dims, on="id", how="left")
    act = {(i, p): v for i, rec in activity.items() for p, v in (rec.get("parts") or {}).items()}
    rows["stem_activity"] = [
        bins.activity_bin(act.get((i, p), {}).get("active_share"), cfg)
        for i, p in zip(rows.id, rows.part, strict=True)
    ]

    priors: dict[str, Any] = {}
    for (part, diff), grp in rows.groupby(["part", "difficulty"], sort=True):
        priors.setdefault(part, {})[diff] = sliced(
            grp, part_features(part, audio=True), DIMS, min_songs
        )

    counts = Counter(
        (p, bins.activity_bin(v.get("active_share"), cfg)) for (i, p), v in act.items() if i in ids
    )
    activity_counts: dict[str, dict[str, int]] = {}
    for (part, label), n in sorted(counts.items()):
        activity_counts.setdefault(part, {})[label] = n

    return {
        "version": 1,
        "scope": "tier 1, S1 train split, one song one sample",
        "gate": "NOT APPLIED (preview only, AC-S13)" if gate is None else _gate_summary(gate, ids),
        "min_songs": min_songs,
        "fallback": POOLED,
        "stats": list(STATS),
        "n_songs": len(ids),
        "stem_activity_counts": activity_counts,
        "parts": priors,
        "section_density": _section_priors(rows, sections, act, cfg, min_songs),
        "gameplay": _gameplay_priors(gameplay, dims, passed, ids, min_songs),
    }


def _gate_summary(gate: pd.DataFrame, ids: set[str]) -> dict[str, Any]:
    g = gate[gate.id.isin(ids)]
    by = {inst: dict(sorted(Counter(x.status).items())) for inst, x in g.groupby("instrument")}
    reasons = Counter(
        c.split("[")[0]
        for fails in g.loc[g.status == "rejected", "fails"].dropna()
        for c in str(fails).split(";")
        if c
    )
    return {
        "songs_gated": int(g.id.nunique()),
        "status_by_instrument": by,
        "reject_reasons": dict(sorted(reasons.items())),
    }


def _section_priors(
    rows: pd.DataFrame,
    sections: pd.DataFrame,
    act: Mapping[tuple[str, str], Mapping[str, Any]],
    cfg: Mapping[str, Any],
    min_songs: int,
) -> dict[str, Any]:
    """Density per section by the section's energy bin: averaged within a song first, then over songs."""
    keys = rows[["id", "part", "difficulty"]].drop_duplicates()
    sec = sections[["id", "part", "difficulty", "section_idx", "density_per_s"]].merge(
        keys, on=["id", "part", "difficulty"]
    )
    if not len(sec):
        return {}
    energy = []
    for i, p, idx in zip(sec.id, sec.part, sec.section_idx, strict=True):
        db = act.get((i, p), {}).get("section_db", {})
        value = db.get(str(idx), db.get(int(idx)))
        energy.append(bins.energy_bin(value, cfg))
    sec = sec.assign(energy=energy)
    per_song = sec.groupby(["part", "difficulty", "energy", "id"]).density_per_s.mean()
    pooled = sec.groupby(["part", "difficulty", "id"]).density_per_s.mean()
    out: dict[str, Any] = {}
    for (part, diff), v in pooled.groupby(level=[0, 1]):
        out.setdefault(part, {})[diff] = {
            "pooled": {"n_songs": len(v), "features": {"density_per_s": summarise(v)}},
            "slices": {},
        }
    for (part, diff, label), v in per_song.groupby(level=[0, 1, 2]):
        out[part][diff]["slices"][f"section_energy={label}"] = (
            {"n_songs": len(v), "fallback": POOLED}
            if len(v) < min_songs
            else {"n_songs": len(v), "features": {"density_per_s": summarise(v)}}
        )
    return out


def _gameplay_priors(
    gameplay: Mapping[str, Mapping[str, Any]],
    dims: pd.DataFrame,
    passed: set[tuple[str, str]] | None,
    ids: set[str],
    min_songs: int,
) -> dict[str, Any]:
    part_rows: list[dict[str, Any]] = []
    song_rows: list[dict[str, Any]] = []
    for i in sorted(ids & set(gameplay)):
        rec = gameplay[i]
        if rec.get("error"):
            continue
        parts = {p: v for p, v in rec["parts"].items() if passed is None or (i, p) in passed}
        part_rows += [{"id": i, "part": p, **v} for p, v in parts.items()]
        if parts:  # sections and BRE count when any instrument's chart passed
            song_rows.append({"id": i, **rec["song"]})
    out: dict[str, Any] = {}
    if part_rows:
        df = pd.DataFrame(part_rows).merge(dims, on="id", how="left")
        for part, grp in df.groupby("part", sort=True):
            feats = [c for c in grp.columns if c not in ("id", "part", "tempo", "genre")]
            feats = [c for c in feats if grp[c].notna().any()]
            out[part] = sliced(grp, feats, ("tempo", "genre"), min_songs)
            out[part]["pooled"]["share_with_sp"] = _sig(float((grp.sp_per_min > 0).mean()))
            out[part]["pooled"]["bre_share"] = _sig(float(grp.has_bre.mean()))
            if part == "drums":
                out[part]["pooled"]["share_with_fills"] = _sig(float((grp.fill_per_min > 0).mean()))
    if song_rows:
        df = pd.DataFrame(song_rows).merge(dims, on="id", how="left")
        feats = ["section_count", "sections_per_min", "section_min_beats", "section_min_s"]
        out["song"] = sliced(df, feats, ("tempo", "genre"), min_songs)
        out["song"]["pooled"]["bre_share"] = _sig(float(df.has_bre.mean()))
    return out


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """P(a > b) - P(a < b), from ranks."""
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([a, b]))
    u = ranks[: len(a)].sum() - len(a) * (len(a) + 1) / 2
    return float(2 * u / (len(a) * len(b)) - 1)


def build_profiles(
    features: pd.DataFrame,
    songs: Sequence[Mapping[str, Any]],
    gate: pd.DataFrame | None,
) -> dict[str, Any]:
    """Eligibility counts every Tier 1-2 gold song (all splits); numbers use gate-passed train charts."""
    totals = Counter(s["charter"] for s in songs if s["charter"])
    eligible = sorted(c for c, n in totals.items() if n >= PROFILE_MIN_CHARTS)
    train = {s["id"]: s["charter"] for s in songs if s["split"] == "train"}
    rows = prepare(features)
    rows = rows[rows.id.isin(set(train))]
    if gate is not None:
        passed = passing_pairs(gate)
        keep = [(i, gate_instrument(p)) in passed for i, p in zip(rows.id, rows.part, strict=True)]
        rows = rows[np.asarray(keep, dtype=bool)]
    charter = rows.id.map(train)

    cells: list[tuple[str, str, str, np.ndarray, np.ndarray]] = []
    for (part, diff), grp in rows.groupby(["part", "difficulty"], sort=True):
        who = charter.loc[grp.index].to_numpy()
        for name in part_features(part, audio=False):
            if name in grp:
                v = grp[name].to_numpy(dtype=float, na_value=np.nan)
                ok = np.isfinite(v)
                cells.append((part, diff, name, v[ok], who[ok]))

    profiles: dict[str, Any] = {}
    for c in eligible:
        best: dict[str, dict[str, Any]] = {}
        for part, diff, name, v, who in cells:
            mine = who == c
            if mine.sum() < PROFILE_MIN_VALUES or (~mine).sum() < PROFILE_MIN_VALUES:
                continue
            a, b = v[mine], v[~mine]
            d = cliffs_delta(a, b)
            if d and (name not in best or abs(d) > abs(best[name]["delta"])):
                best[name] = {
                    "feature": name, "part": part, "difficulty": diff, "delta": _sig(d),
                    "median": _sig(float(np.median(a))), "others_median": _sig(float(np.median(b))),
                    "mean": _sig(float(a.mean())), "others_mean": _sig(float(b.mean())),
                    "n": len(a), "others_n": len(b),
                }  # fmt: skip
        top = sorted(best.values(), key=lambda x: (-abs(x["delta"]), x["feature"]))[:TOP_FEATURES]
        mine_rows = rows[charter == c]
        entry: dict[str, Any] = {
            "charts": totals[c],
            "train_charts_used": int(mine_rows.id.nunique()),
            "parts": {p: int(g.id.nunique()) for p, g in mine_rows.groupby("part")},
            "top_features": top,
        }
        if len(top) < TOP_FEATURES:
            entry["note"] = f"fewer than {TOP_FEATURES} features with {PROFILE_MIN_VALUES}+ charts"
        profiles[c] = entry
    return {
        "version": 1,
        "scope": "tier 1-2; separation against all other charters' train charts (Cliff's delta)",
        "gate": "NOT APPLIED (preview only, AC-S13)" if gate is None else "gate-passed charts only",
        "min_charts": PROFILE_MIN_CHARTS,
        "charters": profiles,
    }


def write_json(data: Mapping[str, Any], path: Path) -> None:
    """Deterministic, compact, atomic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)  # fmt: skip
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)
