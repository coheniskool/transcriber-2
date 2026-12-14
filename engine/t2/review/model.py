"""One logistic regression per part on window errors, with its cutoff rule (T18a sections 4 and 6)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from t2.review.features import FEATURES, GROUPS

SHARES = (0.10, 0.15, 0.20, 0.25)
MODEL_PATH = Path(__file__).with_name("model_v1.json")
MODEL_SCHEMA = "t2.review.model/1"


@dataclass(slots=True)
class Song:
    """One song's windows: features and the frozen error counts."""

    id: str
    X: np.ndarray
    errors: np.ndarray
    opps: np.ndarray


def lift(flagged: np.ndarray, errors: np.ndarray, opps: np.ndarray) -> float:
    """Error rate in flagged windows / error rate in all (both pooled); nan when undefined."""
    fo, total_e, total_o = opps[flagged].sum(), errors.sum(), opps.sum()
    if not fo or not total_e:
        return float("nan")
    return float((errors[flagged].sum() / fo) / (total_e / total_o))


def cutoff_at(p: np.ndarray, share: float) -> float:
    """The probability at which the top `share` of `p` is flagged."""
    k = max(1, round(share * len(p)))
    return float(np.sort(p)[::-1][k - 1])


def pick_cutoff(p: np.ndarray, errors: np.ndarray, opps: np.ndarray) -> tuple[float, float]:
    """(cutoff, share) with the highest training lift; ties go to the larger share."""
    best_lift, best = -np.inf, (cutoff_at(p, SHARES[-1]), SHARES[-1])
    for s in SHARES:
        c = cutoff_at(p, s)
        v = lift(p >= c, errors, opps)
        if not np.isnan(v) and v >= best_lift - 1e-12:
            best_lift, best = v, (c, s)
    return best


def fit(songs: Sequence[Song], features: Sequence[str] = FEATURES) -> dict:
    """Weighted binomial logistic on the training songs, standardised on their windows, plus cutoff."""
    from sklearn.linear_model import LogisticRegression

    cols = [FEATURES.index(f) for f in features]
    X = np.vstack([s.X for s in songs])[:, cols]
    errors = np.concatenate([s.errors for s in songs])
    opps = np.concatenate([s.opps for s in songs])
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = (X - mean) / sd
    use = opps > 0
    y = np.r_[np.ones(use.sum()), np.zeros(use.sum())]
    w = np.r_[errors[use], (opps - errors)[use]]
    keep = w > 0
    if len(np.unique(y[keep])) < 2:
        raise ValueError("training windows have no errors, or nothing but errors")
    clf = LogisticRegression(C=1.0, max_iter=1000)  # the default penalty is l2
    clf.fit(np.vstack([Z[use], Z[use]])[keep], y[keep], sample_weight=w[keep])
    m = {
        "features": list(features),
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }
    p = predict(m, np.vstack([s.X for s in songs]))
    m["cutoff"], m["share"] = pick_cutoff(p, errors, opps)
    return m


def contributions(model: dict, X: np.ndarray) -> np.ndarray:
    """coef x standardised value, (windows, model features). `X` has all 13 columns."""
    cols = [FEATURES.index(f) for f in model["features"]]
    z = (X[:, cols] - np.array(model["mean"])) / np.array(model["sd"])
    return z * np.array(model["coef"])


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    logit = model["intercept"] + contributions(model, X).sum(axis=1)
    return 1.0 / (1.0 + np.exp(-logit))


def loso(songs: Sequence[Song], features: Sequence[str] = FEATURES) -> list[dict]:
    """Per held-out song: scores from a model and cutoff that never saw it."""
    out = []
    for i, held in enumerate(songs):
        train = [s for j, s in enumerate(songs) if j != i]
        m = fit(train, features)
        p = predict(m, held.X)
        out.append(
            {
                "id": held.id,
                "train_ids": [s.id for s in train],
                "p": p,
                "flagged": p >= m["cutoff"],
                "share": m["share"],
            }
        )
    return out


def reasons(model: dict, X: np.ndarray, top: int = 2) -> tuple[list[str], dict[str, float]]:
    """Over one span's windows: the top reason codes by summed positive contribution, and the top
    feature of each with its mean positive contribution."""
    pos = np.maximum(contributions(model, X), 0.0).sum(axis=0)
    by_group: dict[str, float] = {}
    best: dict[str, tuple[float, str]] = {}
    for f, v in zip(model["features"], pos, strict=True):
        g = GROUPS[f]
        if g == "size" or v <= 0:
            continue
        by_group[g] = by_group.get(g, 0.0) + float(v)
        if g not in best or v > best[g][0]:
            best[g] = (float(v), f)
    codes = sorted(by_group, key=lambda g: (-by_group[g], g))[:top]
    return codes, {best[g][1]: round(best[g][0] / len(X), 3) for g in codes}


def save_model(data: dict, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"schema": MODEL_SCHEMA, **data}, indent=1) + "\n"
    path.write_text(text, encoding="utf-8")


def load_model(path: Path = MODEL_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != MODEL_SCHEMA:
        raise ValueError(f"{path}: not a {MODEL_SCHEMA} file")
    return data
