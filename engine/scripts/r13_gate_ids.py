"""R13: the song list for the gate-v2 run: T4b's frozen test set plus the dev candidates (CPU only).

Dev candidates: R6 Set 1 and the T13d songs (the dev songs R20/R21/R25 already tuned on), the 16 real R12 rated
charts, a seeded draw of 20 keys songs (one per artist) from train/val, and a seeded 60 of S7b's val songs
(reducer dev). Writes one id per line to <out>/gate-v2-ids.txt and the draw to <out>/dev-candidates.json.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pandas as pd

from t2 import config
from t2.bench import sets

SEED = 20261210
OUT = Path(r"F:\transcriber-2\out\r13")
SET1 = [
    "Songs/Blink-182 - Stay Together for the Kids", "Songs/Bon Jovi - Lay Your Hands on Me",
    "Songs/Black Rebel Motorcycle Club - Weapon of Choice", "Songs/Di-Rect - Johnny",
    "Songs/3 Doors Down - When I'm Gone", "Songs/Def Leppard - Foolin'",
    "Songs/30 Seconds to Mars - Kings and Queens (Neversoft)",
]  # fmt: skip
T13D = [
    "Songs/Wolfmother - Back Round",
    "Songs/Garbage - Why Do You Love Me",
    "Songs/No Doubt - Bathwater",
]


def main() -> int:
    d = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    art = dict(zip(d.id, d.artist_parts.map(list), strict=True))
    clean = d[d.match_pass.astype(bool) & ~d.dup.astype(bool) & (d.excluded_reason.fillna("") == "")
              & ~d.audio_partial.astype(bool) & d.split.isin(["train", "val"])]  # fmt: skip
    with open(r"F:\transcriber-2\ratings\r12\private\plays.csv", encoding="utf-8") as fh:
        rated = sorted({p["id"] for p in csv.DictReader(fh) if p["kind"] == "real"})
    base = SET1 + T13D + rated
    keys_pool = clean[
        clean.diffs_keys.fillna("").str.contains("X") & (clean.notes_keys.fillna(0) > 0)
    ]
    keys = sets.one_per_artist(
        keys_pool.id, art.__getitem__, SEED, taken=[p for i in base for p in art[i]]
    )[:20]
    gold = json.loads(Path(r"F:\transcriber-2\style\gold-set.json").read_text(encoding="utf-8"))
    val1 = [s["id"] for s in gold if s["tier"] == 1 and s["split"] == "val" and s["id"] in art]
    reducer = sets.seeded_order(val1, SEED)[:60]
    frozen = d[d.test_frozen.astype(bool)].id.tolist()
    ids = sorted(set(frozen) | set(base) | set(keys) | set(reducer))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gate-v2-ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    cand = {
        "seed": SEED,
        "set1": SET1,
        "t13d": T13D,
        "rated": rated,
        "keys": keys,
        "reducer": reducer,
    }
    (OUT / "dev-candidates.json").write_text(
        json.dumps(cand, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(len(ids), "ids;", len(frozen), "frozen;", len(base), "base;", len(keys), "keys;", len(reducer), "reducer",
          file=sys.stderr)  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
