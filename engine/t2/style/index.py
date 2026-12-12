"""S1: tiers, exclusions, dedupe, artist cap and splits for the chart-style gold set.

Input is T4b's index (`ch-index.parquet`, one record per song folder). Output is one record per
song (best version) with tier, split and reason fields, plus counts and an excluded list.
Pure functions on dict records so they test without the library.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

TIERS_PATH = Path(__file__).with_name("tiers.yaml")
TRACKS = ("drums", "guitar", "bass", "rhythm", "keys", "vocals", "guitar_coop")
_TAG_RE = re.compile(r"<[^>]*>")


def load_tiers(path: Path | None = None) -> dict[str, Any]:
    """Read tiers.yaml."""
    return yaml.safe_load((path or TIERS_PATH).read_text(encoding="utf-8"))


def norm(s: Any) -> str:
    """Strip colour tags, lower-case, trim."""
    return _TAG_RE.sub("", str(s or "")).strip().lower()


def classify(rec: dict[str, Any], cfg: dict[str, Any]) -> tuple[int, list[str], str]:
    """Return (tier, tags, excluded_reason) for one folder record. Reason is '' when kept."""
    charter, icon = norm(rec.get("charter")), norm(rec.get("icon"))
    path = norm(rec.get("id") or rec.get("path"))
    t1, t2, ex = cfg["tier1"], cfg["tier2"], cfg["exclude"]
    official = {norm(c) for c in t1["charters"]}
    tags: list[str] = []
    edited = charter not in official and any(o in charter for o in official)
    if charter in official or icon in {norm(i) for i in t1["icons"]}:
        tier = 1
    elif (
        icon in {norm(i) for i in t2["icons"]}
        or charter in {norm(c) for c in t2["charters"]}
        or edited
        and t2.get("edited_official")
    ):
        tier = 2
    else:
        tier = 3
    if edited:
        tags.append("edited-official")
    reason = ""
    if any(w in charter or w in icon for w in ex["words"]) or any(
        w in path for w in ex["path_words"]
    ):
        reason = "fortnite"
    elif (
        icon in {norm(i) for i in ex["icons"]}
        or any(icon.startswith(p) for p in ex["icon_prefixes"])
        or any(w in charter for w in ex["charter_words"])
    ):
        reason = "ghl"
    elif charter in {norm(c) for c in ex["strum_charters"]}:
        reason = "strum-output"
    else:
        for f in ex["flags"]:
            if rec.get(f):
                reason = f
                break
        else:
            if rec.get("match_status") in ex["match_statuses"]:
                reason = f"audio-match-{rec['match_status']}"
    return tier, tags, reason


def _h(seed: int, key: str) -> str:
    return hashlib.sha1(f"{seed}|{key}".encode()).hexdigest()


def _rank(r: dict[str, Any]) -> tuple:
    """Best version of a song: lowest tier, audio-match passed, most stems, most instruments."""
    return (
        r["tier"],
        not r.get("match_pass"),
        -len(r.get("stems") or []),
        -sum(1 for t in TRACKS if r.get(f"diffs_{t}")),
        r["id"],
    )


def _ex(r: dict[str, Any], reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": r["id"], "artist": r.get("artist", ""), "title": r.get("title", ""),
        "tier": r["tier"], "charter": r.get("charter", ""), "icon": r.get("icon", ""),
        "reason": reason, **extra,
    }  # fmt: skip


def build_gold(
    recs: list[dict[str, Any]], cfg: dict[str, Any], split: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Classify, dedupe versions, cap per artist, attach splits.

    Returns {songs, excluded, counts, split}. `songs` holds one representative per song
    across all tiers, with `in_gold` set for those that entered the gold set.
    """
    from t2.data import ch_index

    gcfg = cfg["gold"]
    cap, seed = int(gcfg["cap_per_artist"]), int(gcfg["seed"])
    excluded: list[dict[str, Any]] = []
    live: list[dict[str, Any]] = []
    for r in recs:
        tier, tags, reason = classify(r, cfg)
        r = {**r, "tier": tier, "tags": tags}
        if reason:
            excluded.append(_ex(r, reason))
        else:
            live.append(r)

    by_song: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in live:
        by_song[r["song_key"]].append(r)
    reps: list[dict[str, Any]] = []
    for vs in by_song.values():
        vs.sort(key=_rank)
        reps.append({**vs[0], "n_versions": len(vs), "version_ids": [v["id"] for v in vs]})
        excluded += [_ex(v, "duplicate-version", of=vs[0]["id"]) for v in vs[1:]]

    # splits: T4b's artist-disjoint assignments are reused; new artists are drawn fresh, and all
    # versions of a song share a split because the split is keyed by song.
    split = ch_index.build_splits(
        [{**r, "artist_parts": list(r.get("artist_parts") or []),
          "stems": list(r.get("stems") or []), "excluded_reason": ""} for r in live],
        prior=split, min_test_eligible=0,
    )  # fmt: skip
    for r in reps:
        r["split"] = split["song_split"][r["song_key"]]

    # artist cap: deterministic order; a collaboration counts toward every credited artist
    gold_tiers = set(gcfg["tiers"])
    used: Counter[str] = Counter()
    for r in sorted(reps, key=lambda r: (r["tier"], _h(seed, r["song_key"]))):
        r["in_gold"] = False
        if r["tier"] not in gold_tiers:
            continue
        parts = [a for a in (r.get("artist_parts") or []) if a] or [r.get("artist_key") or ""]
        if any(used[a] >= cap for a in parts):
            excluded.append(_ex(r, "artist-cap"))
            continue
        for a in parts:
            used[a] += 1
        r["in_gold"] = True
    kept = [r for r in reps if r["in_gold"]]
    return {
        "songs": reps,
        "excluded": excluded,
        "counts": count_gold(kept, excluded, reps),
        "split": split,
    }


def count_gold(
    kept: list[dict[str, Any]], excluded: list[dict[str, Any]], reps: list[dict[str, Any]]
) -> dict[str, Any]:
    """Songs per tier x instrument x difficulty, plus exclusion and split tallies."""
    grid: dict[str, dict[str, Counter[str]]] = {}
    for r in kept:
        for t in TRACKS:
            for d in str(r.get(f"diffs_{t}") or ""):
                grid.setdefault(f"tier{r['tier']}", {}).setdefault(t, Counter())[d] += 1
    return {
        "gold_songs_per_tier": dict(Counter(f"tier{r['tier']}" for r in kept)),
        "tier_instrument_difficulty": {
            k: {t: {d: c[d] for d in "EMHX" if d in c} for t, c in v.items()}
            for k, v in grid.items()
        },
        "gold_songs_per_split": dict(Counter(r["split"] for r in kept)),
        "edited_official_gold": sum("edited-official" in r["tags"] for r in kept),
        "songs_all_tiers_per_tier": dict(Counter(f"tier{r['tier']}" for r in reps)),
        "excluded_by_reason": dict(Counter(e["reason"] for e in excluded)),
        "excluded_gold_tier_by_reason": dict(
            Counter(e["reason"] for e in excluded if e["tier"] in (1, 2))
        ),
        "unchecked_audio_in_gold": sum(1 for r in kept if r.get("match_status") == "unchecked"),
    }


def check_gold(kept: list[dict[str, Any]], cap: int) -> list[str]:
    """AC-S11: no artist above the cap, no song (any version) in two splits. Empty = sound."""
    problems: list[str] = []
    per_artist: Counter[str] = Counter()
    for r in kept:
        per_artist.update(a for a in (r.get("artist_parts") or []) if a)
    problems += [f"artist {a!r} has {n} > {cap}" for a, n in per_artist.items() if n > cap]
    song_split: dict[str, str] = {}
    for r in kept:
        if song_split.setdefault(r["song_key"], r["split"]) != r["split"]:
            problems.append(f"song {r['song_key']!r} in two splits")
    return problems


def _clean(r: dict[str, Any]) -> dict[str, Any]:
    """Parquet row to plain python (numpy arrays to lists, NaN to empty)."""
    out: dict[str, Any] = {}
    for k, v in r.items():
        if hasattr(v, "tolist"):
            v = v.tolist()
        elif isinstance(v, float) and math.isnan(v):
            v = ""
        out[k] = v
    return out


def run_index(
    index_path: Path | None = None, out_dir: Path | None = None, tiers_path: Path | None = None
) -> dict[str, Any]:
    """Read T4b's parquet and split.json; write gold-set.json, excluded.json, gold-summary.json."""
    import pandas as pd

    from t2 import config
    from t2.emit import emit

    ds = config.data_root() / "datasets"
    index_path = index_path or ds / "ch-index.parquet"
    out_dir = out_dir or config.data_root() / "style"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [_clean(r) for r in pd.read_parquet(index_path).to_dict("records")]
    sp = ds / "split.json"
    prior = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else None
    cfg = load_tiers(tiers_path)
    res = build_gold(recs, cfg, prior)
    kept = [r for r in res["songs"] if r["in_gold"]]
    problems = check_gold(kept, int(cfg["gold"]["cap_per_artist"]))
    cols = ("id", "artist", "title", "tier", "tags", "split", "charter", "icon", "song_key",
            "n_versions", "version_ids", "match_status", "artist_parts",
            *[f"diffs_{t}" for t in TRACKS])  # fmt: skip
    gold = [{k: r.get(k) for k in cols} for r in kept]
    dump = {"gold-set.json": gold, "excluded.json": res["excluded"],
            "gold-summary.json": {**res["counts"], "ac_s11_problems": problems}}  # fmt: skip
    for name, obj in dump.items():
        (out_dir / name).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    emit(
        type="done", command="style index", out=str(out_dir), gold=len(gold), problems=len(problems)
    )
    return dump["gold-summary.json"]


def register(sub: Any) -> None:
    """Add `t2 style index`."""
    p = sub.add_parser("style", help="chart style analysis")
    ss = p.add_subparsers(dest="style_command", required=True)
    ip = ss.add_parser("index", help="build the gold set from T4b's index (tiers.yaml applied)")
    ip.add_argument("--index", type=Path, default=None, help="ch-index.parquet")
    ip.add_argument("--out", type=Path, default=None, help="default T2_DATA/style")
    ip.add_argument("--tiers", type=Path, default=None, help="alternate tiers.yaml")
    ip.set_defaults(func=_cmd)
    from t2.style import features

    features.register(ss)
    from t2.style import mine

    mine.register(ss)


def _cmd(args: Any) -> int:
    run_index(args.index, args.out, args.tiers)
    return 0
