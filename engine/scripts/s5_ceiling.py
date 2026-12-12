"""S5: human agreement ceiling (CPU only; library read-only).

Stages (each resumable):
  candidates  songs with >= 2 distinct-charter folders per instrument -> <out>/candidates.json (+ ids file for the gate)
  score       both charts gate-passed -> every pair scored with R5's `score_part` -> <out>/pairs.jsonl
  report      per-instrument ceiling with bootstrap intervals (per song, artist cap) -> <out>/ceiling.json

Nothing here tunes anything: the ceiling is a measurement of chart against chart. Locked-set songs (R13 manifests)
are scored but flagged, and the headline excludes them.

    PYTHONPATH=. python scripts/s5_ceiling.py candidates|score|report
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from t2 import config
from t2.style.index import classify, load_tiers, norm

OUT = Path(r"F:\transcriber-2\out\s5")
GATE_CSV = OUT / "gate-v3.csv"
INSTR = (
    "drums",
    "guitar",
    "bass",
    "keys",
)  # vocals: no onset-lane metric for chart-vs-chart here, see S5.md
DUR_TOL_S = 3.0
ARTIST_CAP = 10


def _expert(row, inst: str) -> bool:
    return "X" in str(row.get(f"diffs_{inst}") or "") and int(row.get(f"notes_{inst}") or 0) > 0


def eligible_frame() -> pd.DataFrame:
    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    cfg = load_tiers()
    keep = []
    for r in d.to_dict("records"):
        _, tags, reason = classify(r, cfg)
        # `dup` (a "[dupN]" folder suffix) is allowed: a second folder of a song is the point of S5; one chart per
        # charter is kept below, so a true copy never pairs with itself.
        if reason == "dup":
            reason = ""
        keep.append(
            not r["chart_error"]
            and not reason
            and "edited-official" not in tags
            and not r["edited_official"]
            and not r["audio_partial"]
        )
    d = d[keep].copy()
    d["matched"] = d.match_pass.astype(bool)
    d["cnorm"] = d.charter.map(norm)
    return d


def candidates() -> dict:
    d = eligible_frame()
    out: dict[str, list] = {}
    for inst in INSTR:
        sub = d[[_expert(r, inst) for r in d.to_dict("records")]]
        groups = []
        for key, g in sub.groupby("song_key"):
            # one folder per charter (same charter = same chart, e.g. "2x Bass Pedal" variants)
            g = g.sort_values("id").drop_duplicates("cnorm")
            if len(g) < 2:
                continue
            ids = []
            for _, r in g.iterrows():
                ids.append(r["id"])
            # pairs whose audio duration agrees
            rows = {r["id"]: r for _, r in g.iterrows()}
            pairs = [
                (a, b)
                for a, b in itertools.combinations(ids, 2)
                if abs(rows[a].duration_s - rows[b].duration_s) <= DUR_TOL_S
            ]
            if pairs:
                groups.append(
                    {
                        "song_key": key,
                        "artist": g.iloc[0].artist,
                        "ids": ids,
                        "pairs": pairs,
                        "pairs_matched": [
                            p for p in pairs if rows[p[0]].matched and rows[p[1]].matched
                        ],
                    }
                )
        out[inst] = groups
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "candidates.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ids = sorted({i for inst in out.values() for g in inst for p in g["pairs"] for i in p})
    (OUT / "candidate-ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    for inst, g in out.items():
        print(
            inst,
            len(g),
            "songs",
            sum(len(x["pairs"]) for x in g),
            "pairs;",
            sum(bool(x["pairs_matched"]) for x in g),
            "songs with a both-audio-matched pair",
            file=sys.stderr,
        )
    print(len(ids), "folders to gate", file=sys.stderr)
    return out


def _cand_ids() -> list[str]:
    return [i for i in (OUT / "candidate-ids.txt").read_text(encoding="utf-8").split("\n") if i]


def match() -> None:
    """T4b's audio-match check for candidate folders the index never checked (dup and unchecked ones).

    Same calibrated thresholds (`ch-calibration.json`); envelopes go to a private cache under OUT. The shared
    index is not rewritten.
    """
    import shutil
    from collections import Counter

    from t2.data import ch_index as ci

    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    ids = _cand_ids()
    recs = [r for r in d[d.id.isin(ids)].to_dict("records")]
    for r in recs:
        r["dup"] = False  # a [dupN] folder is a second version here, and apply_scores would skip it
        r["stem_files"] = r["stem_files"]
    src, cache = config.datasets_dir() / "ch-cache", OUT / "ch-cache"
    todo = []
    for r in recs:
        j, _n = ci._cache_paths(cache, r["id"])
        sj, _ = ci._cache_paths(src, r["id"])
        if sj.is_file() and not j.is_file():
            j.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sj, j)
        if j.is_file():
            todo.append((r["id"], r["path"], str(cache)))
    stat = Counter(
        st.split()[0] for _, st in ci._par_map(ci._audio_task, todo, 8, "audio", every=25)
    )
    print("audio:", dict(stat), file=sys.stderr)
    calib = json.loads((config.datasets_dir() / "ch-calibration.json").read_text(encoding="utf-8"))
    pairs = ci.load_pairs(cache, recs)
    ci.apply_scores(recs, pairs, calib)
    res = {
        r["id"]: {
            k: r[k]
            for k in (
                "match_status",
                "match_method",
                "match_score",
                "match_offset_s",
                "match_pass",
                "audio_partial",
            )
        }
        for r in recs
    }
    (OUT / "match.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(Counter(v["match_status"] for v in res.values()), file=sys.stderr)


def gate() -> None:
    """gate-v3 (default thresholds) on the candidate folders whose audio matches."""
    from multiprocessing import Pool

    from t2.gate import batch as gb

    m = json.loads((OUT / "match.json").read_text(encoding="utf-8"))
    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    songs = []
    for r in d[d.id.isin(_cand_ids())].sort_values("id").to_dict("records"):
        r = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
        r.update(m[r["id"]])
        r["dup"] = False
        songs.append(r)
    cache = OUT / "gate-v3-cache"
    cache.mkdir(parents=True, exist_ok=True)
    init = (
        None,
        str(config.data_root() / "ratings"),
        str(config.datasets_dir() / "autogen-charters.txt"),
        str(cache),
    )
    rows: list[dict] = []
    with Pool(1, initializer=gb._init, initargs=init) as pool:
        for i, got in enumerate(pool.imap(gb._work, songs, chunksize=1), 1):
            rows += got
            if i % 10 == 0:
                print(i, "/", len(songs), file=sys.stderr, flush=True)
    gb.write_csv(rows, GATE_CSV)
    print(json.dumps(gb.summary(rows), indent=1))


def _passed() -> dict[tuple[str, str], dict]:
    """(id, instrument) -> gate row, for rows that passed (status screened or verified, no fails)."""
    g = pd.read_csv(GATE_CSV, keep_default_na=False)
    g = g[g.status.isin(["screened", "verified"])]
    return {(r["id"], r["instrument"]): r for r in g.to_dict("records")}


def _locked() -> set[str]:
    out: set[str] = set()
    for f in Path(r"F:\transcriber-2\sets\r13").glob("*-locked.json"):
        out |= set(json.loads(f.read_text(encoding="utf-8"))["ids"])
    return out


def score() -> None:
    """Every pair with both charts gate-passed, scored with R5's `score_part` (A = reference, B = prediction).

    The primary offset maps B into A's clock through each chart's own gate offset (`audio = chart + a`):
    pred - a with a = a_A - a_B. The raw clock (0) and the searched offset are R5's secondary columns.
    """
    from t2.bench.canon import canonicalise
    from t2.bench.eval_v2 import score_part
    from t2.overrides.chart_ref import read_chart_part

    cands = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    passed = _passed()
    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    locked = _locked()
    outp = OUT / "pairs.jsonl"
    with outp.open("w", encoding="utf-8") as fh:
        for inst, groups in cands.items():
            for g in groups:
                for a, b in g["pairs"]:
                    ra, rb = passed.get((a, inst)), passed.get((b, inst))
                    row = {
                        "instrument": inst,
                        "song_key": g["song_key"],
                        "artist": g["artist"],
                        "a": a,
                        "b": b,
                        "charter_a": d.loc[a, "charter"],
                        "charter_b": d.loc[b, "charter"],
                        "tier_a": int(d.loc[a, "tier"]),
                        "tier_b": int(d.loc[b, "tier"]),
                        "locked": a in locked or b in locked,
                        "gate_a": ra is not None,
                        "gate_b": rb is not None,
                    }
                    if ra is None or rb is None:
                        row["result"] = None
                        fh.write(json.dumps(row) + "\n")
                        continue
                    try:
                        ta = canonicalise(
                            read_chart_part(Path(d.loc[a, "path"]), inst).track, side="reference"
                        )
                        tb = canonicalise(
                            read_chart_part(Path(d.loc[b, "path"]), inst).track, side="reference"
                        )
                        aa, ab = ra["a_ms"], rb["a_ms"]
                        off = (float(aa) - float(ab)) / 1000 if aa != "" and ab != "" else None
                        res = score_part(ta, tb, off)
                        row["offset_s"] = off
                        row["a_ms"] = [aa, ab]
                        row["result"] = res
                    except Exception as e:  # noqa: BLE001 - recorded, not hidden
                        row["result"] = None
                        row["error"] = repr(e)[:200]
                    fh.write(json.dumps(row, default=str) + "\n")
    print("wrote", outp, file=sys.stderr)


def _cap_artists(songs: list[dict], cap: int = ARTIST_CAP) -> list[dict]:
    import hashlib

    by: dict[str, list[dict]] = defaultdict(list)
    for s in songs:
        by[norm(s["artist"])].append(s)
    out = []
    for lst in by.values():
        lst.sort(key=lambda s: hashlib.sha1(s["song_key"].encode()).hexdigest())
        out += lst[:cap]
    return sorted(out, key=lambda s: s["song_key"])


def _metric(res: dict, name: str):
    o = res.get("onset") or {}
    if name == "f1_25":
        return (o.get("25") or {}).get("f1")
    if name == "f1_50":
        return (o.get("50") or {}).get("f1")
    if name == "f1_100":
        return (o.get("100") or {}).get("f1")
    if name == "lane_f1_50":
        return ((res.get("lane_correct") or {}).get("50") or {}).get("f1")
    if name == "lane_acc":
        return (res.get("lane_accuracy") or {}).get("value")
    if name == "median_abs_ms":
        return (res.get("timing") or {}).get("median_abs_ms")
    if name == "bias_ms":
        return (res.get("timing") or {}).get("bias_ms")
    if name == "searched_f1_50":
        return (res.get("searched") or {}).get("f1")
    if name == "f1_at_0":
        return res.get("f1_at_0")
    if name == "dir_agree":
        return (res.get("direction") or {}).get("agreement")
    if name == "chord_agree":
        return (res.get("chord") or {}).get("agreement")
    if name == "tom_cym":
        return (res.get("tom_cymbal") or {}).get("accuracy")
    return None


METRICS = (
    "f1_25",
    "f1_50",
    "f1_100",
    "lane_f1_50",
    "lane_acc",
    "median_abs_ms",
    "bias_ms",
    "searched_f1_50",
    "f1_at_0",
    "dir_agree",
    "chord_agree",
    "tom_cym",
)


def report() -> None:
    """Per instrument at Expert: per-song mean over pairs, artist cap, bootstrap (R5's `bootstrap_mean`)."""
    from t2.bench.eval_stats import bootstrap_mean

    rows = [
        json.loads(line) for line in (OUT / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    cands = json.loads((OUT / "candidates.json").read_text(encoding="utf-8"))
    out: dict = {"instruments": {}}
    for inst in INSTR:
        scored = [
            r
            for r in rows
            if r["instrument"] == inst
            and r.get("result")
            and r["result"].get("scored")
            and r["result"].get("onset")
        ]
        per_song: dict[str, dict] = {}
        for r in scored:
            s = per_song.setdefault(
                r["song_key"],
                {"song_key": r["song_key"], "artist": r["artist"], "pairs": [], "locked": False},
            )
            s["pairs"].append(r)
            s["locked"] |= r["locked"]
        songs = list(per_song.values())
        for s in songs:
            for m in METRICS:
                v = [x for x in (_metric(p["result"], m) for p in s["pairs"]) if x is not None]
                s[m] = float(np.mean(v)) if v else None
        entry: dict = {
            "gated_pairs": len(scored),
            "songs_scored": len(songs),
            "funnel": {
                "songs_with_2_charters": len(cands[inst]),
                "pairs": sum(len(g["pairs"]) for g in cands[inst]),
                "pairs_both_audio_matched": sum(len(g["pairs_matched"]) for g in cands[inst]),
                "pairs_both_gate_passed": sum(
                    1 for r in rows if r["instrument"] == inst and r["gate_a"] and r["gate_b"]
                ),
                "pairs_one_gate_passed": sum(
                    1 for r in rows if r["instrument"] == inst and r["gate_a"] != r["gate_b"]
                ),
            },
        }
        # a song whose every pair is note-for-note identical (lane F1 1.0 at the primary offset) is one chart
        # copied between folders, not two charters' judgement; shown as a sensitivity, not dropped from "all"
        for s in songs:
            s["copy"] = all((_metric(p["result"], "lane_f1_50") or 0) >= 0.999 for p in s["pairs"])
        for label, pool in (
            ("all", songs),
            ("excluding_locked", [s for s in songs if not s["locked"]]),
            ("excluding_copies", [s for s in songs if not s["copy"] and not s["locked"]]),
        ):
            capped = _cap_artists(pool)
            ent = {
                "n_songs": len(capped),
                "n_artists": len({norm(s["artist"]) for s in capped}),
                "meets_ac_s9": len(capped) >= 10,
            }
            for m in METRICS:
                vals = [s[m] for s in capped if s[m] is not None]
                if vals:
                    ent[m] = bootstrap_mean(vals)
            entry[label] = ent
        entry["songs"] = [
            {
                k: s[k]
                for k in (
                    "song_key",
                    "artist",
                    "locked",
                    "copy",
                    "f1_50",
                    "lane_f1_50",
                    "searched_f1_50",
                    "f1_at_0",
                )
            }
            | {
                "n_pairs": len(s["pairs"]),
                "charters": [[p["charter_a"], p["charter_b"]] for p in s["pairs"]],
            }
            for s in songs
        ]
        out["instruments"][inst] = entry
    (OUT / "ceiling.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    for inst, e in out["instruments"].items():
        for label in ("all", "excluding_locked", "excluding_copies"):
            x = e[label]
            f = x.get("f1_50") or {}
            print(
                inst,
                label,
                "songs",
                x["n_songs"],
                "artists",
                x["n_artists"],
                "F1@50",
                f.get("mean"),
                f.get("lo"),
                f.get("hi"),
            )


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "candidates"
    {"candidates": candidates, "match": match, "gate": gate, "score": score, "report": report}[
        cmd
    ]()
