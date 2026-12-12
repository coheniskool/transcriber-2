"""S7d step 2: features, fit, the single dev tuning round and the dev report. CPU only, resumable.

Needs the gate CSV of `s7d_gate.py`. Stages, each skipped on a rerun once its file exists: features per
part, one file per model, `tune.json` per (part, step), `s7d-dev.json`. The locked set is not scored here:
its manifest is read only for its ids, to check AC-S11.

    python scripts/s7d_train_dev.py [--out DIR] [--gate CSV]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from t2 import config
from t2.bench import sets
from t2.gate.config import GATE_VERSION, load_thresholds
from t2.style import reducer as R
from t2.style import reducer_eval as E
from t2.style import reducer_train as T
from t2.style.reducer_features import AR_NAMES, DRUM_NAMES, FRET_NAMES


def parse(argv: list[str] | None) -> argparse.Namespace:
    data = config.data_root()
    ap = argparse.ArgumentParser(description="S7d: fit, tune on reducer-dev, report")
    ap.add_argument("--gate", type=Path, default=config.out_dir() / "s7d" / "chart-gate-train.csv")
    ap.add_argument("--reduction", type=Path, default=data / "style" / "reduction")
    ap.add_argument("--gold", type=Path, default=data / "style" / "gold-set.json")
    ap.add_argument("--manifests", type=Path, default=data / "sets" / "r13")
    ap.add_argument("--index", type=Path, default=config.datasets_dir() / "ch-index.parquet")
    ap.add_argument("--out", type=Path, default=R.reducer_dir())
    ap.add_argument("--allow-partial-gate", action="store_true", help="smoke runs only")
    ap.add_argument("--dev-limit", type=int, default=None, help="smoke runs: songs per part")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    out = a.out
    features = out / "features"
    features.mkdir(parents=True, exist_ok=True)

    # ── inputs and checks ──
    with a.gate.open(encoding="utf-8", newline="") as fh:
        gate_rows = list(csv.DictReader(fh))
    versions = {r["gate_version"] for r in gate_rows}
    if versions != {GATE_VERSION}:
        raise SystemExit(f"gate CSV versions {versions}, need {GATE_VERSION}")
    aliases = json.loads((a.reduction / "aliases.json").read_text(encoding="utf-8"))
    gold = json.loads(a.gold.read_text(encoding="utf-8"))
    split_train = {s["id"] for s in gold if s["tier"] == 1 and s["split"] == "train"}
    train_aliases = [al for al, i in aliases.items() if i in split_train]
    covered = {r["id"] for r in gate_rows}
    share = sum(aliases[al] in covered for al in train_aliases) / max(len(train_aliases), 1)
    if share < 0.98 and not a.allow_partial_gate:
        raise SystemExit(
            f"gate CSV covers {share:.0%} of the train songs; finish s7d_gate.py first"
        )
    manifests = {
        n: sets.load_manifest(a.manifests / f"{n}.json") for n in ("reducer-dev", "reducer-locked")
    }
    allowed = T.allowed_aliases(gate_rows, aliases, train_aliases)
    train_ids = sorted({aliases[al] for v in allowed.values() for al in v})
    T.check_disjoint(train_ids, manifests)
    print("gate status (train):", json.dumps(E.counts_by_status(gate_rows)), flush=True)

    fp = T.fingerprint(allowed)
    fp_path = out / "fingerprint.json"
    if fp_path.is_file() and json.loads(fp_path.read_text())["sha256"] != fp:
        raise SystemExit(f"{out} was built from other ids or features; use a new --out")
    T._write_json(fp_path, {"sha256": fp})
    T._write_json(out / "train-ids.json", train_ids)

    # ── features ──
    infos = {}
    for part in R.MODEL_PARTS:
        done = features / f"{part}.json"
        if done.is_file():
            infos[part] = json.loads(done.read_text(encoding="utf-8"))
            continue
        T._log(f"features {part}: {len(allowed[part])} gate-passed train songs")
        songs = T.read_songs(a.reduction / "train.jsonl.gz", part)
        infos[part] = T.build_part(part, songs, allowed[part], features)
        T._log(f"  {infos[part]['songs']} songs, {infos[part]['counts']}")
    bands = E.build_bands({p: i["samples"] for p, i in infos.items()})
    T._write_json(out / "bands.json", bands)
    T._write_json(out / "trigrams.json", {p: i["trigrams"] for p, i in infos.items()})

    # ── fit ──
    models = T.fit_all(features, out)

    # ── manifest ──
    man_path = out / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
    else:
        import sklearn

        errs = sum(
            int(float(r.get("scan_errors_other") or 0))
            for r in gate_rows
            if r["id"] in set(train_ids)
        )
        man = {
            "version": R.VERSION,
            "gate_version": GATE_VERSION,
            "thresholds_sha256": load_thresholds(None).sha256,
            "sklearn": sklearn.__version__,
            "train_ids_sha256": fp,
            "train_songs": {p: infos[p]["songs"] for p in R.MODEL_PARTS},
            "gate_status": E.counts_by_status(gate_rows),
            "pair_filter": {p: infos[p]["counts"] for p in R.MODEL_PARTS},
            "scan_errors_other_train": errs,
            "features": {"fret": FRET_NAMES, "drums": DRUM_NAMES, "ar": AR_NAMES},
            "hyperparameters": T.PARAMS,
            "bands_merged": bands["merged"],
            "manifests": {n: m["sha256"] for n, m in manifests.items()},
            "manifest_gate_version": manifests["reducer-dev"].get("gate_version"),
            "settings": {},
            "frozen": False,
        }
    man["models"] = models
    T._write_json(man_path, man)

    # ── dev: one tuning round ──
    dev = manifests["reducer-dev"]["ids_by_instrument"]
    dev = {p: sorted(dev[p])[: a.dev_limit] for p in R.MODEL_PARTS}
    charts = T.load_charts([i for v in dev.values() for i in v], a.index)
    if not man["frozen"]:
        tune_path = out / "tune.json"
        done = json.loads(tune_path.read_text(encoding="utf-8")) if tune_path.is_file() else {}
        bundle = R.Bundle(out, settings={})
        for part in R.MODEL_PARTS:
            T.tune_part(
                part, [charts[i] for i in dev[part]], bundle, done,
                lambda d: T._write_json(tune_path, d),
            )  # fmt: skip
        man["settings"] = {k: v["setting"] for k, v in done.items()}
        man["dev_tuning"] = done
        man["frozen"] = True
        T._write_json(man_path, man)

    # ── dev report ──
    report_path = out / "s7d-dev.json"
    if not report_path.is_file():
        bundle = R.Bundle(out)
        tri = json.loads((out / "trigrams.json").read_text(encoding="utf-8"))
        seen = {f"{p}-{t}": {tuple(x) for x in v} for p, d in tri.items() for t, v in d.items()}
        from t2.style.reduction_dataset import alias

        rows = []
        for part in R.MODEL_PARTS:
            T._log(f"score dev {part}: {len(dev[part])} songs")
            for i in dev[part]:
                rows += E.score_song(alias(i), charts[i], part, bundle, seen=seen, decompose=True)
        cells = E.summarise(rows)
        T._write_json(
            report_path,
            {
                "set": "reducer-dev",
                "note": "tuned on these songs; the verdict comes from the locked set only",
                "cells": cells,
                "chain_loss": E.chain_loss(cells),
                "outside_band": E.outside_band(rows),
                "settings": man["settings"],
                "rows": rows,
            },
        )
        (out / "s7d-dev.md").write_text(E.table(cells), encoding="utf-8")
    print((out / "s7d-dev.md").read_text(encoding="utf-8"))
    n_dev = {p: len(v) for p, v in dev.items()}
    print(f"done: {out} (dev songs {n_dev}, mean dev F1 "
          f"{np.mean([v['dev_mean_f1'] for v in man.get('dev_tuning', {}).values()]):.3f})")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
