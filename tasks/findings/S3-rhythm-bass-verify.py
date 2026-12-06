"""S3 Step 1: is the `rhythm` stem the bass audio on songs that chart bass but ship no `bass` stem?

Run from engine/ with PYTHONPATH=. : python ../tasks/findings/S3-rhythm-bass-verify.py [out.json]

Sample (seed 20261204): 30 affected songs (bass chart, `rhythm` + `guitar` stems, no `bass` stem, no rhythm part),
Tier 1 first, at most one song per artist. 30 controls (real `bass` + `guitar` stems), same rule.
Per song, on the bass Expert chart: for each candidate stem, estimate_offset -> shift, then aud_recall,
aud_precision (audio_align's own definitions, TOL_S = 60 ms) and F1 = 2PR/(P+R). Spectral centroid = RMS-weighted
mean of librosa's spectral centroid over the stem.
"""

from __future__ import annotations

import json
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import t2.style.audio_align as AA
from t2 import config
from t2.style.features import _read, build_jobs, track_onsets

SEED = 20261204
N = 30


def centroid(y: np.ndarray) -> float:
    import librosa

    c = librosa.feature.spectral_centroid(y=y, sr=AA.SR, hop_length=AA.HOP)[0]
    w = librosa.feature.rms(y=y, frame_length=2048, hop_length=AA.HOP)[0]
    n = min(len(c), len(w))
    return float((c[:n] * w[:n]).sum() / max(w[:n].sum(), 1e-9))


def score(chart_t: np.ndarray, folder: Path, files: list[str]) -> dict:
    stem = AA.Stem(AA.load_audio([folder / f for f in files]))
    lag, mad, pairs = AA.estimate_offset(chart_t, stem.t)
    shift = 0.0 if np.isnan(lag) else lag
    ct = np.sort(chart_t + shift)
    rec = float(AA._matched(stem.t, ct, AA.TOL_S).mean()) if len(stem.t) else float("nan")
    pre = float(AA._matched(ct, stem.t, AA.TOL_S).mean()) if len(stem.t) else float("nan")
    f1 = 2 * rec * pre / (rec + pre) if rec + pre > 0 else 0.0
    return {"recall": rec, "precision": pre, "f1": f1, "sync_pairs": pairs, "lag_ms": lag * 1000,
            "n_audio": len(stem.t), "centroid_hz": centroid(stem.y)}  # fmt: skip


def one(job: dict) -> dict:
    folder = Path(job["path"])
    sf = json.loads(job["stem_files"])
    chart, _ = _read(folder, job["chart_format"])
    tr = next(t for t in chart.tracks if t.part == "bass" and (t.difficulty or "none") == "expert")
    ct = np.array([o.time for o in track_onsets(tr)]) + chart.audio_offset
    out = {"id": job["id"], "n_chart": len(ct), "kind": job["kind"], "tier": job["tier"]}
    for k in job["cands"]:
        try:
            out[k] = score(ct, folder, sf[k])
        except Exception as e:  # noqa: BLE001
            out[k] = {"error": f"{type(e).__name__}: {e}"[:120]}
    return out


def main() -> None:
    root = config.data_root()
    jobs = build_jobs(root / "style" / "gold-set.json", root / "datasets" / "ch-index.parquet",
                      tier=None, limit=None, mode="audio", stems_only=True)  # fmt: skip
    feat = pd.read_parquet(root / "style" / "features.parquet")
    parts = feat.groupby("id")["part"].apply(set).to_dict()
    idx = pd.read_parquet(root / "datasets" / "ch-index.parquet").set_index("id")
    cand_aff, cand_ctl = [], []
    for j in jobs:
        sf = json.loads(j["stem_files"])
        p = parts.get(j["id"], set())
        if "bass" not in p or "guitar" not in sf:
            continue
        j["artist"] = str(idx.loc[j["id"], "artist_key"])
        if "rhythm" in sf and "bass" not in sf and "rhythm" not in p:
            cand_aff.append({**j, "kind": "affected", "cands": ["rhythm", "guitar"]})
        elif "bass" in sf:
            cand_ctl.append({**j, "kind": "control", "cands": ["bass", "guitar"]})
    rng = random.Random(SEED)

    def pick(c: list[dict]) -> list[dict]:
        c = sorted(c, key=lambda j: j["id"])
        rng.shuffle(c)
        c.sort(key=lambda j: j["tier"] != 1)  # stable: Tier 1 first, shuffled within
        seen, out = set(), []
        for j in c:
            if j["artist"] not in seen:
                seen.add(j["artist"])
                out.append(j)
            if len(out) == N:
                break
        return out

    sample = pick(cand_aff) + pick(cand_ctl)
    print("population: affected", len(cand_aff), "controls", len(cand_ctl), flush=True)
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(one, sample))
    Path(sys.argv[1] if len(sys.argv) > 1 else "s3-rhythm-bass-verify.json").write_text(
        json.dumps({"seed": SEED, "results": res}, indent=1), encoding="utf-8")
    for kind, a, b in (("affected", "rhythm", "guitar"), ("control", "bass", "guitar")):
        rs = [r for r in res if r["kind"] == kind and "error" not in r[a] and "error" not in r[b]]
        wins = sum(r[a]["f1"] > r[b]["f1"] for r in rs)
        low = sum(r[a]["centroid_hz"] < r[b]["centroid_hz"] for r in rs)
        both = sum(r[a]["f1"] > r[b]["f1"] and r[a]["centroid_hz"] < r[b]["centroid_hz"] for r in rs)
        print(kind, "n", len(rs), f"{a} F1 > {b} F1:", wins, f"centroid lower:", low, "both:", both)


if __name__ == "__main__":
    main()
