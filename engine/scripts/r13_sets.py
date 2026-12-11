"""R13: freeze the dev and locked sets per benchmark from the gate-v2 run (R4 section 6.1). CPU only.

Inputs: `<out>/chart-gate-v2.csv` (gate-v2 over T4b's frozen test set plus the dev candidates of
`r13_gate_ids.py`), `ch-index.parquet`, `strum-leakage.csv`, R14b's redraw rows, S1's gold set.
Writes one manifest per (benchmark, set) to `T2_DATA/sets/r13/`, plus `<out>/sets-summary.json` and the
selection-bias table (`<out>/bias.json`). Refuses to overwrite a frozen manifest with a different body.

Rules (written before the manifests were drawn):
- Truth = gate status verified or screened for that instrument (gate-v2). Seed 20261210.
- Dev = the songs already used for tuning (R6 Set 1, T13d), the 16 real R12 rated charts, the keys draw and the
  reducer draw. Locked = T4b's frozen test set minus every artist of any dev song (artist parts, so a split
  artist name still collides).
- Charts locked list L (drums, guitar, bass, vocals): the R14b real-release rows that pass drums, one per artist
  (Escape the Day excluded: its upload is the Rock Band edition), then a seeded one-per-artist draw of
  STRUM-comparison-eligible songs (`strum-holdout`, or `unknown` with the artist not in STRUM's training) that
  pass drums, to 25 songs. Each instrument's manifest is L filtered on that instrument's gate pass.
- Keys locked: 12 songs, one per artist, L members first. Tempo locked: 3 per R20 class (change, drift,
  half-time candidate, steady), L members first, STRUM-train songs excluded. Reducer: S7b's test songs in the
  frozen set (locked) and the val draw (dev), per instrument.

Usage (cwd = engine/):  PYTHONPATH=. .venv/Scripts/python.exe scripts/r13_sets.py [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from t2 import config
from t2.bench import sets

SEED = 20261210
OUT = Path(r"F:\transcriber-2\out\r13")
GATE = OUT / "chart-gate-v2.csv"
R14B = Path(r"F:\transcriber-2\out\r14b-redraw\r14b-summary.json")
CANDIDATES = Path(__file__).resolve().parents[2] / "tasks" / "findings" / "R14b-candidates.json"
GOLD = Path(r"F:\transcriber-2\style\gold-set.json")
L_SIZE, KEYS_N, TEMPO_PER_CLASS = 25, 12, 3
RELEASE_EXCLUDED = {"HlbXMbgzVTw"}  # Escape the Day: "Rock Band 3 Edition" upload (R14b caveat)


def _drum_events_per_beat(folder: Path) -> float | None:
    """Expert drum events per charted quarter note, over the stretches where the kit plays (gaps < 2 s)."""
    from t2.gate.events import read_events

    try:
        ev, _ = read_events(folder, "drums")
    except Exception:  # noqa: BLE001 - a song without a readable drum chart has no half-time evidence
        return None
    if len(ev) < 2:
        return None
    dt = np.diff(ev.t)
    keep = dt < 2.0
    beats = float(np.sum(dt[keep] / ev.beat_s[:-1][keep]))
    return int(keep.sum()) / beats if beats > 0 else None


def tempo_info(folder: Path) -> dict:
    from t2.bench.tempo_bench import chart_note_extent, chart_tempo

    try:
        tm = chart_tempo(folder)
        lo, hi = chart_note_extent(folder)
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:120]}
    prof = sets.tempo_profile([(c.time, c.bpm) for c in tm.tempos], hi, start_s=lo)
    epb = _drum_events_per_beat(folder)
    return {**prof, "drum_events_per_beat": None if epb is None else round(epb, 2),
            "class": sets.tempo_class(prof, epb)}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(GATE.open(newline="", encoding="utf-8")))
    gv = {r["gate_version"] for r in rows}
    sha = {r["thresholds_sha256"] for r in rows}
    assert gv == {"gate-v2"} and len(sha) == 1, (gv, sha)
    meta = {
        "gate_version": "gate-v2",
        "thresholds_sha256": sha.pop(),
        "seed": SEED,
        "made_by": "R13 2026-12-10",
    }
    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet").set_index("id")
    art = {i: list(p) for i, p in d.artist_parts.items()}
    artist_of = art.__getitem__
    leak = {
        r["id"]: r
        for r in csv.DictReader(
            (config.datasets_dir() / "strum-leakage.csv").open(encoding="utf-8")
        )
    }

    def eligible(i: str) -> bool:  # R4 section 6.3
        r = leak.get(i, {"tag": "unknown", "artist_in_strum_train": "True"})
        return r["tag"] == "strum-holdout" or (
            r["tag"] == "unknown" and r["artist_in_strum_train"] == "False"
        )

    def not_train(i: str) -> bool:
        return leak.get(i, {}).get("tag") != "in-strum-train"

    ok = {inst: sets.passing(rows, inst) for inst in ("drums", "guitar", "bass", "vocals", "keys")}
    cand = json.loads((OUT / "dev-candidates.json").read_text(encoding="utf-8"))
    tuned = cand["set1"] + cand["t13d"]
    dev_base = tuned + cand["rated"]
    gold = json.load(GOLD.open(encoding="utf-8"))
    s7b_test = sorted(
        s["id"] for s in gold if s["tier"] == 1 and s["split"] == "test" and s["id"] in d.index
    )

    man: dict[tuple[str, str], dict] = {}

    def put(bench, set_name, ids, rule, **extra):
        man[(bench, set_name)] = sets.manifest(bench, set_name, ids, rule=rule, **meta, **extra)

    # ── dev ───────────────────────────────────────────────────────────────────────────────────────
    for inst in ("drums", "guitar", "bass", "vocals"):
        put(inst, "dev", [i for i in dev_base if i in ok[inst]],
            f"R6 Set 1 + T13d + R12 real rated charts that pass {inst} (gate-v2)")  # fmt: skip
    put("keys", "dev", [i for i in dev_base + cand["keys"] if i in ok["keys"]],
        "dev songs above plus a seeded one-per-artist train/val keys draw (20), keys pass")  # fmt: skip
    put("tempo", "dev", [i for i in tuned if i in ok["drums"]],
        "R20/R21 dev tempo songs (R6 Set 1 + T13d) that pass drums")  # fmt: skip
    red_dev = {
        inst: sorted(i for i in cand["reducer"] if i in ok[inst])
        for inst in ("drums", "guitar", "bass", "keys")
    }
    put("reducer", "dev", sorted({i for v in red_dev.values() for i in v}),
        "seeded 60 of S7b's val songs, per instrument that instrument's gate pass", ids_by_instrument=red_dev)  # fmt: skip
    dev_ids = (
        {i for (b, s), m in man.items() if s == "dev" for i in m["ids"]}
        | set(dev_base)
        | set(cand["keys"])
    )
    dev_ids |= set(cand["reducer"])
    dev_parts = {p for i in dev_ids for p in artist_of(i)}

    # ── locked pool ─────────────────────────────────────────────────────────────────────────────────
    frozen = [i for i in d.index[d.test_frozen.astype(bool)] if not set(artist_of(i)) & dev_parts]
    frozen_set = set(frozen)
    summ = json.loads(R14B.read_text(encoding="utf-8"))
    vid2id = {
        c["video_id"]: c["song_id"] for c in json.loads(CANDIDATES.read_text(encoding="utf-8"))
    }
    release_all = sorted(vid2id[r["video_id"]] for r in summ["rows"] if r["passed"])
    release = [i for i in release_all if i in frozen_set and i in ok["drums"]
               and not any(vid2id.get(v) == i for v in RELEASE_EXCLUDED)]  # fmt: skip
    L = sets.one_per_artist(release, artist_of, SEED)
    used = [p for i in L for p in artist_of(i)]
    fill = [i for i in frozen if i in ok["drums"] and eligible(i) and i not in L]
    L += sets.one_per_artist(fill, artist_of, SEED, taken=used)[: L_SIZE - len(L)]
    rel_in_L = sorted(set(L) & set(release))
    for inst in ("drums", "guitar", "bass", "vocals"):
        ids = [i for i in L if i in ok[inst]]
        put(inst, "locked", ids, "charts locked list L filtered on this instrument's gate pass",
            release_ids=sorted(set(ids) & set(rel_in_L)))  # fmt: skip
    keys_pool = [i for i in frozen if i in ok["keys"]]
    keys = [i for i in L if i in ok["keys"]]
    keys += sets.one_per_artist([i for i in keys_pool if i not in keys], artist_of, SEED,
                                taken=[p for i in keys for p in artist_of(i)])  # fmt: skip
    put("keys", "locked", keys[:KEYS_N], "keys pass; L members first, then one per artist, seeded")

    # tempo: classify L and the drums-passing, not-STRUM-train frozen pool
    tpool = [i for i in L] + [
        i
        for i in sets.seeded_order(frozen, SEED)
        if i not in L and i in ok["drums"] and not_train(i)
    ]
    tinfo: dict[str, dict] = {}
    chosen: dict[str, list[str]] = {c: [] for c in sets.TEMPO_CLASSES}
    taken: set[str] = set()
    for i in tpool:
        if all(len(v) >= TEMPO_PER_CLASS for v in chosen.values()):
            break
        tinfo[i] = tempo_info(Path(d.loc[i, "path"]))
        c = tinfo[i].get("class")
        if c and len(chosen[c]) < TEMPO_PER_CLASS and not set(artist_of(i)) & taken:
            chosen[c].append(i)
            taken |= set(artist_of(i))
    put("tempo", "locked", [i for v in chosen.values() for i in v],
        f"{TEMPO_PER_CLASS} per R20 class, L first, STRUM-train excluded, one per artist",
        classes={c: sorted(v) for c, v in chosen.items()})  # fmt: skip
    for i in man[("tempo", "dev")]["ids"]:
        tinfo.setdefault(i, tempo_info(Path(d.loc[i, "path"])))
    red_lock = {inst: sorted(i for i in s7b_test if i in frozen_set and i in ok[inst])
                for inst in ("drums", "guitar", "bass", "keys")}  # fmt: skip
    put("reducer", "locked", sorted({i for v in red_lock.values() for i in v}),
        "S7b test songs in the frozen set, per instrument that instrument's gate pass", ids_by_instrument=red_lock)  # fmt: skip

    # ── checks ──────────────────────────────────────────────────────────────────────────────────────
    problems = []
    all_dev = {i for (b, s), m in man.items() if s == "dev" for i in m["ids"]}
    all_lock = {i for (b, s), m in man.items() if s == "locked" for i in m["ids"]}
    if ov := sets.artist_overlap(all_dev | dev_ids, all_lock, artist_of):
        problems.append(f"dev/locked artist overlap: {ov}")
    for (b, s), m in man.items():
        need = 10 if s == "locked" else 8
        if b != "reducer" and m["n"] < need:
            problems.append(f"{b}-{s}: {m['n']} songs < {need}")
        bad = [i for i in m["ids"] if b in ok and i not in ok[b]]
        if bad:
            problems.append(f"{b}-{s}: not gate-passed {bad}")
    for inst in ("drums", "guitar", "bass"):
        if len(man[(inst, "locked")]["release_ids"]) < 5:
            problems.append(
                f"{inst}-locked: {len(man[(inst, 'locked')]['release_ids'])} real-release songs < 5"
            )
    for c, v in chosen.items():
        if len(v) < 2:
            problems.append(f"tempo-locked: class {c} has {len(v)} songs < 2")

    summary = {
        "meta": meta, "problems": problems,
        "sets": {f"{b}-{s}": {"n": m["n"], "sha256": m["sha256"], **({"release": len(m["release_ids"])}
                 if "release_ids" in m else {})} for (b, s), m in sorted(man.items())},
        "L": L, "release_passing_drums": release, "release_all": release_all,
        "excluded_dev_artists_frozen": sorted(set(d.index[d.test_frozen.astype(bool)]) - frozen_set),
        "tempo_info": tinfo,
        "leakage_counts": {f"{b}-{s}": dict(Counter(leak.get(i, {}).get("tag", "unknown") for i in m["ids"]))
                           for (b, s), m in man.items()},
    }  # fmt: skip
    summary["bias"] = bias_table(rows, d, frozen_set)
    print(json.dumps({k: summary[k] for k in ("problems", "sets")}, indent=1))
    (OUT / "sets-summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8"
    )
    if not a.dry_run:
        folder = config.data_root() / "sets" / "r13"
        for m in man.values():
            sets.write_manifest(m, folder)
        print("manifests ->", folder, file=sys.stderr)
    return 0


def bias_table(rows: list[dict], d: pd.DataFrame, frozen: set[str]) -> dict:
    """SPEC 6.9 on the frozen test set: passed vs rejected per instrument on tier, note density, genre."""
    out: dict = {}
    for inst in ("drums", "guitar", "bass"):
        sel = [
            r
            for r in rows
            if r["instrument"] == inst
            and r["id"] in d.index
            and bool(d.loc[r["id"], "test_frozen"])
        ]
        grp: dict[str, list[str]] = {"pass": [], "rejected": [], "untestable": []}
        for r in sel:
            k = (
                "pass"
                if r["status"] in sets.PASSING
                else ("rejected" if r["status"] == "rejected" else "untestable")
            )
            grp[k].append(r["id"])
        res = {}
        for k, ids in grp.items():
            if not ids:
                continue
            sub = d.loc[ids]
            dens = (
                sub[f"notes_{inst}"].astype(float) / sub.duration_s.astype(float).clip(lower=1)
            ).dropna()
            res[k] = {
                "n": len(ids),
                "tier": dict(Counter(sub.tier.astype(int))),
                "notes_per_s_median": round(float(dens.median()), 2),
                "notes_per_s_iqr": [
                    round(float(dens.quantile(0.25)), 2),
                    round(float(dens.quantile(0.75)), 2),
                ],
                "duration_s_median": round(float(sub.duration_s.astype(float).median()), 1),
                "genre_top": dict(
                    Counter(sub.genre.fillna("").str.lower().str.strip()).most_common(5)
                ),
            }
        reasons = Counter(c.split("[")[0] for r in sel for c in r["fails"].split(";") if c)
        out[inst] = {**res, "fail_reasons": dict(reasons.most_common())}
    return out


if __name__ == "__main__":
    sys.exit(main())
