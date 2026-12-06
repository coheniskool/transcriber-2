"""R12 selection logic: fixed code order, seeded selection, play order and the A/B split.

Pure functions of ids, tiers and a seed, so tests need no library. The rules come from
`tasks/findings/R9-aaron-request.md` ("R12 selection from Aaron's kept codes") and SPEC-chart-gate.md
section 6, with the boss ruling of 2026-12-05: the pool is Aaron's 38 kept songs, the code order is
fixed BEFORE anything is selected, and the order manifest carries no tier.

Order of operations (each step reads only the previous steps' output):

1. `fix_order`  : seeded permutation of the kept ids -> codes K01..K38; `order_manifest` hashes it.
2. `select`     : in code order, the last 3 Tier 1 songs are reserved for damage, the first 16 of the
                  rest are rated, one of the 16 (seeded) is repeated.
3. `play_order` : seeded shuffle of the 20 plays; the repeat is at least 8 plays after its first play.
4. `split_halves`: halves A and B, stratified by (damaged, tier), the repeat pair in one half.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

SEED = 20261201
N_RATED = 16
N_DAMAGED = 3
MIN_REPEAT_GAP = 8
DAMAGE_KINDS = ("drift_1pct", "delete_15pct", "swap_kick_snare")
MANIFEST_VERSION = "r12-order-v1"


class PlanError(ValueError):
    """The kept set cannot satisfy the selection rules (reported, never silently redrawn)."""


def sha256_json(obj) -> str:
    """Hash of the canonical JSON dump (sorted keys, no spaces)."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# 1. code order -------------------------------------------------------------------------------


def fix_order(ids: Sequence[str], seed: int = SEED) -> list[str]:
    """Seeded permutation of `ids`. The input is sorted first, so the result does not depend on the order
    the caller listed them in. Takes ids only: no tier, no familiarity, no audio."""
    uniq = sorted(set(ids))
    if len(uniq) != len(list(ids)):
        raise PlanError("duplicate ids in the kept set")
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return [uniq[i] for i in perm]


def order_manifest(order: Sequence[str], seed: int = SEED) -> dict:
    """The fixed code order. Codes `K01`.. are the working codes for the selection rules; they are not the
    folder codes Aaron sees (`R01`..)."""
    entries = [{"k": f"K{i + 1:02d}", "id": sid} for i, sid in enumerate(order)]
    body = {"version": MANIFEST_VERSION, "seed": seed, "n": len(entries), "order": entries}
    return {**body, "sha256": sha256_json(body)}


def order_from_manifest(m: Mapping) -> list[str]:
    body = {k: m[k] for k in ("version", "seed", "n", "order")}
    if sha256_json(body) != m.get("sha256"):
        raise PlanError("order manifest hash does not match its content")
    return [e["id"] for e in m["order"]]


# 2. selection --------------------------------------------------------------------------------


@dataclass
class Selection:
    order_sha256: str
    rated: list[str]  # first N_RATED non-reserved ids, in code order
    damaged: list[tuple[str, str]]  # (id, damage kind), in code order
    repeat_id: str
    tier_counts_rated: dict[int, int]
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "order_sha256": self.order_sha256,
            "rated": self.rated,
            "damaged": [{"id": i, "kind": k} for i, k in self.damaged],
            "repeat_id": self.repeat_id,
            "tier_counts_rated": {str(k): v for k, v in sorted(self.tier_counts_rated.items())},
            "warnings": self.warnings,
        }


def select(
    manifest: Mapping,
    tiers: Mapping[str, int],
    seed: int = SEED,
    n_rated: int = N_RATED,
    n_damaged: int = N_DAMAGED,
) -> Selection:
    """Apply the R9 rule to a fixed order. `tiers` is only read here, after the order is fixed."""
    order = order_from_manifest(manifest)
    missing = [i for i in order if i not in tiers]
    if missing:
        raise PlanError(f"no tier for {len(missing)} kept ids, e.g. {missing[0]}")
    tier1 = [i for i in order if tiers[i] == 1]
    if len(tier1) < n_damaged:
        raise PlanError(f"only {len(tier1)} Tier 1 songs kept, need {n_damaged} for damaged charts")
    reserved = tier1[-n_damaged:]  # the last Tier 1 songs in code order
    rest = [i for i in order if i not in reserved]
    if len(rest) < n_rated:
        raise PlanError(f"only {len(rest)} songs left after reserving damage, need {n_rated}")
    rated = rest[:n_rated]
    kinds = list(np.random.default_rng(seed + 2).permutation(list(DAMAGE_KINDS))[:n_damaged])
    damaged = [(i, str(k)) for i, k in zip(reserved, kinds, strict=True)]
    repeat_id = rated[int(np.random.default_rng(seed + 1).integers(len(rated)))]
    counts = {t: sum(1 for i in rated if tiers[i] == t) for t in (1, 2, 3)}
    warnings = [
        f"fewer than 4 Tier {t} songs among the {n_rated} rated ({n}); not redrawn, per the R9 rule"
        for t, n in counts.items()
        if n < 4
    ]
    return Selection(manifest["sha256"], rated, damaged, repeat_id, counts, warnings)


# 3. play order -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Play:
    n: int  # 1-based play number
    code: str  # R01..
    kind: str  # real | damaged | repeat
    id: str
    damage: str = ""  # damage kind, for damaged
    repeat_of: str = ""  # code of the first play, for repeat


def play_order(sel: Selection, seed: int = SEED, min_gap: int = MIN_REPEAT_GAP) -> list[Play]:
    """Seeded shuffle of the plays. Rejection sampling keeps the repeat at least `min_gap` plays after
    the first play of the same song (the draw is deterministic, the loop is bounded)."""
    items: list[tuple[str, str, str]] = [("real", i, "") for i in sel.rated]
    items += [("damaged", i, k) for i, k in sel.damaged]
    items.append(("repeat", sel.repeat_id, ""))
    n = len(items)
    rng = np.random.default_rng(seed + 3)
    for _ in range(10_000):
        perm = [int(x) for x in rng.permutation(n)]
        pos = {items[j][0:2]: p for p, j in enumerate(perm)}
        first = pos[("real", sel.repeat_id)]
        again = pos[("repeat", sel.repeat_id)]
        if again - first >= min_gap:
            break
    else:  # pragma: no cover - cannot happen for n >= 2 * min_gap
        raise PlanError("no play order satisfies the repeat gap")
    plays: list[Play] = []
    code_of_first = f"R{first + 1:02d}"
    for p, j in enumerate(perm):
        kind, sid, dmg = items[j]
        plays.append(
            Play(p + 1, f"R{p + 1:02d}", kind, sid, dmg, code_of_first if kind == "repeat" else "")
        )
    return plays


# 4. A/B split --------------------------------------------------------------------------------


def split_halves(plays: Sequence[Play], tiers: Mapping[str, int], seed: int = SEED) -> dict[str, str]:
    """Code -> "A" or "B". Units are distinct charts (the repeat shares its first play's half). Strata are
    (damaged, tier); within a stratum the units are shuffled and dealt A, B, A, ... starting with the half
    that is currently smaller, so odd strata do not all pile into A."""
    units = [p for p in plays if p.kind != "repeat"]
    strata: dict[tuple[bool, int], list[Play]] = {}
    for p in units:
        strata.setdefault((p.kind == "damaged", int(tiers[p.id])), []).append(p)
    rng = np.random.default_rng(seed)
    half: dict[str, str] = {}
    n = {"A": 0, "B": 0}
    for key in sorted(strata):
        members = sorted(strata[key], key=lambda p: p.id)
        for idx in rng.permutation(len(members)):
            p = members[int(idx)]
            h = "A" if n["A"] <= n["B"] else "B"
            half[p.code] = h
            n[h] += 1
    for p in plays:
        if p.kind == "repeat":
            half[p.code] = half[p.repeat_of]
    return half
