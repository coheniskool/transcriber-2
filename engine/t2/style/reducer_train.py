"""S7d: training data, fitting and the single dev tuning round (S7a sections 4 and 7).

Every stage writes its result to disk as it finishes and is skipped on a rerun, so a stopped job resumes.
A fingerprint of the training ids and feature lists guards the cache: if either changes, it refuses to mix.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from t2.bench import sets
from t2.schema import Chart
from t2.style import reducer as R
from t2.style import reducer_eval as E
from t2.style.reducer_features import (
    AR_NAMES,
    DRUM_NAMES,
    FRET_NAMES,
    ar_columns,
    end_seconds,
    unit_features,
)

SEED = 20261211
PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.1,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 50,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": SEED,
}
MIN_SHAPE_FREQ = 0.001
MAX_FIT_MINUTES = 45.0
PROBE_ITERS = 10
PROBE_ROWS = 200_000  # smaller fits cannot pass the time limit
TAUS = tuple(sorted((round(0.30 + 0.05 * i, 2) for i in range(9)), key=lambda t: abs(t - 0.5)))


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Training set ────────────────────────────────────────────────────────────────


def allowed_aliases(
    gate_rows: list[dict[str, str]], aliases: dict[str, str], train_aliases: Iterable[str]
) -> dict[str, set[str]]:
    """Per model part, the train songs whose gate row for that instrument passed (AC-S13)."""
    train = set(train_aliases)
    return {
        part: {
            a
            for a, song_id in aliases.items()
            if a in train and song_id in sets.passing(gate_rows, part)
        }
        for part in R.MODEL_PARTS
    }


def check_disjoint(train_ids: Iterable[str], manifests: dict[str, dict]) -> None:
    """AC-S11: no training song in a dev or locked manifest, and no song in both manifests."""
    train = set(train_ids)
    for name, m in manifests.items():
        both = train & set(m["ids"])
        if both:
            raise ValueError(f"AC-S11: {len(both)} training songs are in {name}, e.g. {min(both)}")
    names = list(manifests)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = set(manifests[a]["ids"]) & set(manifests[b]["ids"])
            if both:
                raise ValueError(f"AC-S11: {len(both)} songs in both {a} and {b}")


def fingerprint(allowed: dict[str, set[str]]) -> str:
    body = {
        "allowed": {k: sorted(v) for k, v in sorted(allowed.items())},
        "features": [FRET_NAMES, DRUM_NAMES, AR_NAMES],
        "version": R.VERSION,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def read_songs(path: Path, part: str) -> Iterator[tuple[str, dict[str, dict]]]:
    """(alias, {target difficulty: row}) of one part; S7b writes a song's pairs together."""
    needle = f'"part":"{part}"'
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = (json.loads(line) for line in fh if needle in line)
        for alias, group in groupby(rows, key=lambda r: r["alias"]):
            yield alias, {r["dst"]: r for r in group if r["part"] == part}


def step_arrays(part: str, row: dict, duration_s: float) -> dict[str, Any] | None:
    """Training arrays of one human pair, or a `drop` reason (pair sanity)."""
    drums = part == "drums"
    src = [r for r in row["from"] if not (drums and "double_kick" in r[3])]
    dst = E.onset_masks(part, row["to"])
    src_ticks = {r[0] for r in src}
    if not dst or not src:
        return {"drop": "empty"}
    if sum(t in src_ticks for t, _ in dst) / len(dst) < E.CAP_SHARE:
        return {"drop": "lower_in_upper"}
    if len(dst) / len(src_ticks) > 1.0:
        return {"drop": "kept_share"}
    u = unit_features(
        part,
        src,
        res=row["res"],
        tempos=row["tempos"],
        ts=row["ts"],
        spans=row["src_spans"],
        duration_s=duration_s,
    )
    if drums:
        truth = {(r[0], r[1]) for r in row["to"]}
        y = np.array([(t, ln) in truth for t, ln in zip(u.tick, u.lane, strict=True)], np.int8)
        return {"X": u.X, "y": y}
    target = dict(dst)
    kept = np.array([i for i, t in enumerate(u.o_tick.tolist()) if t in target], dtype=int)
    y = np.array([t in target for t in u.o_tick.tolist()], np.int8)
    shapes = np.array([target[t] for t in u.o_tick[kept].tolist()], dtype=np.int64)
    prev_shape = np.r_[-1, shapes[:-1]][: len(kept)]
    prev_low = np.r_[np.nan, u.o_low[kept][:-1]][: len(kept)]
    return {
        "X": u.X,
        "y": y,
        "Xs": u.X[kept],
        "ys": shapes,
        "ar": ar_columns(prev_shape, u.o_low[kept], prev_low),
    }


def _stack(parts: list[np.ndarray], width: int = 0) -> np.ndarray:
    if parts:
        return np.concatenate(parts)
    return np.zeros((0, width), np.float32)


def build_part(
    part: str, songs: Iterable[tuple[str, dict[str, dict]]], allowed: set[str], out: Path
) -> dict[str, Any]:
    """Write `<part>-<step>.npz` for the three steps, then `<part>.json` (counts, band samples,
    target trigrams) as the done marker."""
    store: dict[str, dict[str, list]] = {t: defaultdict(list) for t in R.TARGETS}
    samples: dict[str, list] = {t: [] for t in R.TARGETS}
    seen: dict[str, set] = {t: set() for t in R.TARGETS}
    counts: dict[str, Counter] = {t: Counter() for t in R.TARGETS}
    used: set[str] = set()
    for alias, pairs in songs:
        if alias not in allowed:
            continue
        base = pairs.get("hard") or next(iter(pairs.values()))
        dur = end_seconds(base["from"], part, base["res"], base["tempos"])
        for to, row in pairs.items():
            bpm = float(np.median([b for _, b in row["tempos"]])) if row["tempos"] else 120.0
            # bands and trigrams come from the gate-passed human charts, before the pair filter
            samples[to].append((bpm, E.values_from_rows(part, row["to"], dur)))
            seen[to].update(E.trigrams([m for _, m in E.onset_masks(part, row["to"])]))
            a = step_arrays(part, row, dur)
            counts[to]["pairs"] += 1
            if "drop" in a:
                counts[to][f"dropped_{a['drop']}"] += 1
                continue
            used.add(alias)
            s = store[to]
            g = len(s["X"])
            for k, v in a.items():
                s[k].append(v)
            s["g"].append(np.full(len(a["y"]), g, np.int32))
            if "ys" in a:
                s["gs"].append(np.full(len(a["ys"]), g, np.int32))
    width = len(DRUM_NAMES if part == "drums" else FRET_NAMES)
    for to, s in store.items():
        arrays = {
            "X": _stack(s["X"], width),
            "y": _stack(s["y"]) if s["y"] else np.zeros(0, np.int8),
            "g": _stack(s["g"]) if s["g"] else np.zeros(0, np.int32),
        }
        if part != "drums":
            arrays |= {
                "Xs": _stack(s["Xs"], width),
                "ys": _stack(s["ys"]) if s["ys"] else np.zeros(0, np.int64),
                "ar": _stack(s["ar"], len(AR_NAMES)),
                "gs": _stack(s["gs"]) if s["gs"] else np.zeros(0, np.int32),
            }
        tmp = out / f"{part}-{to}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, out / f"{part}-{to}.npz")
        counts[to]["units"] = len(arrays["y"])
    info = {
        "songs": len(used),
        "allowed": len(allowed),
        "counts": {t: dict(c) for t, c in counts.items()},
        "samples": samples,
        "trigrams": {t: sorted(map(list, v)) for t, v in seen.items()},
    }
    _write_json(out / f"{part}.json", info)
    return info


# ── Fitting ─────────────────────────────────────────────────────────────────────


def weights(groups: np.ndarray) -> np.ndarray:
    """Equal total weight per (song, step), rescaled to mean 1."""
    n = np.bincount(groups)
    w = 1.0 / n[groups]
    return w / w.mean()


def subsample(groups: np.ndarray, share: float, seed: int = SEED) -> np.ndarray:
    """Row indices keeping `share` of every group."""
    rng = np.random.default_rng(seed)
    keep = []
    for idx in np.split(np.argsort(groups, kind="stable"), np.cumsum(np.bincount(groups))[:-1]):
        if len(idx):
            keep.append(rng.choice(idx, size=max(1, round(len(idx) * share)), replace=False))
    return np.sort(np.concatenate(keep))


def vocabulary(ys: np.ndarray) -> np.ndarray:
    values, n = np.unique(ys, return_counts=True)
    return values[n >= MIN_SHAPE_FREQ * len(ys)]


def fit_model(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, *, max_minutes: float = MAX_FIT_MINUTES
) -> tuple[Any, dict[str, Any]]:
    from sklearn.ensemble import HistGradientBoostingClassifier

    classes = np.unique(y)
    info: dict[str, Any] = {"rows": len(y), "classes": len(classes), "subsampled": False}
    if len(classes) < 2:
        return R.Constant(int(classes[0]) if len(classes) else 0), info
    t0 = time.time()
    if len(y) > PROBE_ROWS:
        probe = HistGradientBoostingClassifier(**{**PARAMS, "max_iter": PROBE_ITERS})
        probe.fit(X, y, sample_weight=weights(groups))
        projected = (time.time() - t0) * PARAMS["max_iter"] / PROBE_ITERS / 60
        info["projected_minutes"] = round(projected, 1)
        if projected > max_minutes:
            at = subsample(groups, 0.5)
            X, y, groups = X[at], y[at], groups[at]
            info |= {"subsampled": True, "rows_fitted": len(y)}
        t0 = time.time()
    model = HistGradientBoostingClassifier(**PARAMS)
    model.fit(X, y, sample_weight=weights(groups))
    info["fit_seconds"] = round(time.time() - t0, 1)
    return model, info


def _save_model(model: Any, info: dict, out: Path, name: str) -> None:
    import joblib

    tmp = out / f"{name}.joblib.tmp"
    joblib.dump(model, tmp, compress=3)
    os.replace(tmp, out / f"{name}.joblib")
    _write_json(out / f"{name}.info.json", info)


def fit_all(features: Path, out: Path) -> dict[str, dict]:
    infos: dict[str, dict] = {}
    for part in R.MODEL_PARTS:
        for to in R.TARGETS:
            kinds = ["keep"] if part == "drums" else ["keep", "b0", "bar"]
            for kind in kinds:
                name = f"keep-{part}-{to}" if kind == "keep" else f"shape-{part}-{to}-{kind}"
                done = out / f"{name}.info.json"
                if done.is_file() and (out / f"{name}.joblib").is_file():
                    infos[name] = json.loads(done.read_text(encoding="utf-8"))
                    continue
                with np.load(features / f"{part}-{to}.npz") as z:
                    if kind == "keep":
                        X, y, g = z["X"], z["y"], z["g"]
                        extra: dict[str, Any] = {}
                    else:
                        ys = z["ys"]
                        vocab = vocabulary(ys)
                        at = np.isin(ys, vocab)
                        X, y, g = z["Xs"][at], ys[at], z["gs"][at]
                        if kind == "bar":
                            X = np.hstack([X, z["ar"][at]])
                        extra = {
                            "vocabulary": vocab.tolist(),
                            "rows_out_of_vocabulary": int((~at).sum()),
                        }
                if not len(y):
                    raise ValueError(f"{name}: no training rows")
                _log(f"fit {name}: {len(y)} rows, {X.shape[1]} features")
                model, info = fit_model(X, y, g)
                info |= extra
                _save_model(model, info, out, name)
                infos[name] = info
                _log(f"  done {name}: {info}")
    return infos


# ── Dev tuning ──────────────────────────────────────────────────────────────────


def grid(part: str) -> list[R.Setting]:
    """Defaults first, so a tie keeps the setting closest to the start values."""
    ars = (False,) if part == "drums" else (False, True)
    return [R.Setting(t, ar, g) for t in TAUS for ar in ars for g in (True, False)]


def tune_part(
    part: str,
    charts: list[Chart],
    bundle: R.Bundle,
    done: dict[str, dict],
    save: Any = None,
) -> dict[str, dict]:
    """One pass per step, hard then medium then easy, on the direct (chained) rows. `done` entries are
    reused: a step is tuned once."""
    charts = [c for c in charts if E._has(c.track(part, "expert"))]  # type: ignore[arg-type]
    metas = [R.chart_meta(c) for c in charts]
    durs = [
        R.duration_of(c, c.track(part, "expert"), m)  # type: ignore[arg-type]
        for c, m in zip(charts, metas, strict=True)
    ]
    cur = [c.track(part, "expert") for c in charts]  # type: ignore[arg-type]
    for to in R.TARGETS:
        keep_model = bundle.model(f"keep-{part}-{to}")
        preps = [
            R.prepare(t, m, keep_model, d)  # type: ignore[arg-type]
            for t, m, d in zip(cur, metas, durs, strict=True)
        ]
        human = [c.track(part, to) for c in charts]  # type: ignore[arg-type]
        scored = [i for i, h in enumerate(human) if E._has(h)]
        key = f"{part}-{to}"
        if key not in done:
            best: tuple[float, R.Setting] | None = None
            for s in grid(part):
                out = R.step_batch([preps[i] for i in scored], part, to, s, bundle)
                f1 = [E.agreement(human[i], o)["f1"] for i, o in zip(scored, out, strict=True)]  # type: ignore[arg-type]
                mean = float(np.mean(f1)) if f1 else 0.0
                if best is None or mean > best[0]:
                    best = (mean, s)
            assert best is not None
            done[key] = {
                "setting": R.settings_dict({key: best[1]})[key],
                "dev_mean_f1": best[0],
                "songs": len(scored),
            }
            _log(f"tuned {key}: {done[key]}")
            if save:
                save(done)
        cur = R.step_batch(preps, part, to, R.Setting(**done[key]["setting"]), bundle)
    return done


# ── Charts ──────────────────────────────────────────────────────────────────────


def load_charts(ids: Iterable[str], index_path: Path) -> dict[str, Chart]:
    """Parsed charts by song id; a manifest song that cannot be read is an error, never skipped."""
    from t2.style.reduction_dataset import make_loader

    load = make_loader(index_path)
    out: dict[str, Chart] = {}
    for i in sorted(set(ids)):
        chart = load({"id": i})
        if chart is None:
            raise ValueError(f"song not in the index: {i}")
        out[i] = chart
    return out
