"""`eval-v2` report: aggregation, tables T0-T9 (R4 section 11), provenance (section 10), locked-run log
(section 6.2), controls and the regression verdicts.

A `SongRow` is one dict per (song, instrument, arm):
`{song, instrument, arm, tier, leakage_tag, artist_in_strum_train, in_envelope, offset: OffsetRecord dict,
score: score_part dict, strum: strum_method dict | None, vocals: VocalScore dict | None, gate: str}`.
Instruments are always ordered drums, guitar, bass, keys, vocals; arms release, summed. Verified and unverified
results stay separate: blocked rows are printed with their reason, never dropped.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from t2.bench import eval_stats as st
from t2.bench.eval_v2 import pooled_f1
from t2.bench.offsets import headline_blocked

PROTOCOL = "eval-v2"
SCHEMA = "t2-bench-charts/2"
INSTRUMENTS = ("drums", "guitar", "bass", "keys", "vocals")
ARMS = ("release", "summed")
GATED = (
    "drums",
    "guitar",
)  # first-reported instruments; bass after its own baseline (R4 section 8)
MIN_N_KEYS = 8

REQUIRED_PROVENANCE = (
    "t2_commit", "dirty", "branch", "date_utc", "host", "python", "uv_lock_sha256", "strum_commit",
    "aligner_version", "bootstrap", "set", "manifest_sha256", "arms", "cache",
)  # fmt: skip

STRUM_FOOTNOTE = (
    "STRUM method column: STRUM's own `eval_benchmark.py` (`onset_f1` and `_search_best_offset`, imported from "
    "vendor/strum), tolerance 100 ms, the offset searched per song and per instrument, tp/fp/fn pooled over "
    "songs. The paper, as R3 reads it, reports 100 ms with one offset per song chosen on drums and applied to "
    "all instruments; the script's default tolerance is 50 ms. This column therefore follows the script with "
    "the paper's tolerance. Not in STRUM training data = strum-holdout plus unknown (artist not in STRUM's "
    "lists): leakage screened by name, not proven."
)

KEYS_GATE_NOTE = "blocked (n < 8)"


# ── helpers ─────────────────────────────────────────────────────────────────────


def _get(d, *path):
    for p in path:
        if d is None:
            return None
        d = d.get(p) if isinstance(d, Mapping) else None
    return d


def _scored(rows: Sequence[dict]) -> list[dict]:
    return [r for r in rows if _get(r, "score", "scored")]


def _has_offset(r: dict) -> bool:
    return _get(r, "score", "onset") is not None


def _ordered(rows: Sequence[dict]) -> list[tuple[str, str, list[dict]]]:
    out = []
    for inst in INSTRUMENTS:
        for arm in ARMS:
            sel = [r for r in rows if r["instrument"] == inst and r["arm"] == arm]
            if sel:
                out.append((inst, arm, sel))
    return out


def fmt(cell: dict | None, nd: int = 3) -> str:
    """`mean [lo, hi]`; `n<8` where no interval exists."""
    if not cell or cell.get("mean") is None:
        return "-"
    s = f"{cell['mean']:.{nd}f}"
    if cell["lo"] is None:
        return f"{s} (n<8)"
    return f"{s} [{cell['lo']:.{nd}f}, {cell['hi']:.{nd}f}]"


def _vals(rows, getter):
    return [getter(r) for r in rows if getter(r) is not None]


def _g(*path):
    return lambda r: _get(r, "score", *path)


def metric_getters() -> dict[str, tuple]:
    """name -> (getter, higher_is_better, point unit) for the metrics the regression rule can use."""
    return {
        "onset_f1_50": (_g("onset", "50", "f1"), True, "rate"),
        "lane_f1_50": (_g("lane_correct", "50", "f1"), True, "rate"),
        "median_abs_ms": (_g("timing", "median_abs_ms"), False, "ms"),
        "onset_f1_25": (_g("onset", "25", "f1"), True, "rate"),
        "onset_f1_100": (_g("onset", "100", "f1"), True, "rate"),
        "lane_accuracy": (_g("lane_accuracy", "value"), True, "rate"),
        "bias_ms": (_g("timing", "bias_ms"), None, "ms"),
    }


# ── tables ──────────────────────────────────────────────────────────────────────


def t1_headline(rows: Sequence[dict]) -> list[dict]:
    out = []
    for inst, arm, sel in _ordered(rows):
        sc = _scored(sel)
        have = [r for r in sc if _has_offset(r)]
        n_missing = len(sc) - len(have)
        blocked = headline_blocked(len(sc), n_missing)
        # +-25 mean leaves out songs whose offset came from a non-drum signal (R4 section 1)
        drum_sig = [r for r in have if "offset_non_drum" not in (_get(r, "offset", "flags") or [])]
        env_in = sum(bool(r.get("in_envelope", True)) for r in sc)
        cell = lambda getter, rs=have: st.bootstrap_mean(_vals(rs, getter))
        out.append(
            {
                "instrument": inst,
                "arm": arm,
                "songs_in_env": env_in,
                "songs_out_env": len(sc) - env_in,
                "n_scored": len(sc),
                "n_unscored": len(sel) - len(sc),
                "no_offset": n_missing,
                "blocked": blocked,
                "onset_f1_50": cell(_g("onset", "50", "f1")),
                "p_50": cell(_g("onset", "50", "p")),
                "r_50": cell(_g("onset", "50", "r")),
                "f1_25": cell(_g("onset", "25", "f1"), drum_sig),
                "f1_100": cell(_g("onset", "100", "f1")),
                "lane_f1_50": cell(_g("lane_correct", "50", "f1")),
                "median_abs_ms": cell(_g("timing", "median_abs_ms")),
                "bias_ms": cell(_g("timing", "bias_ms")),
                "gate": _gate_text(inst, sc),
            }
        )
    return out


def t1_envelope(rows: Sequence[dict]) -> list[dict]:
    """T1 again, in-envelope and out-of-envelope songs apart (R4 section 11; AC9)."""
    out = []
    for label, inside in (("in", True), ("out", False)):
        sel = [r for r in rows if bool(r.get("in_envelope", True)) is inside]
        out += [{**r, "envelope": label} for r in t1_headline(sel)]
    return out


def _gate_text(inst: str, scored: Sequence[dict]) -> str:
    if inst == "keys" and len(scored) < MIN_N_KEYS:
        return KEYS_GATE_NOTE
    if inst == "vocals":
        return "reported only (vocals never gate)"
    return "reported only (no baseline)" if inst in GATED else "reported only"


def t2_strum(rows: Sequence[dict], published: Mapping[str, float] | None = None) -> list[dict]:
    """AC9: in-envelope, leakage-screened rows only; pooled STRUM-method F1 against STRUM's published figure.

    One line per arm (a song is never pooled twice). With two arms there is also `per song`: each song once,
    its release row where it has one, else its summed row; AC9 asks for one set that includes real releases."""
    published = published or {}
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    views = [(a, [r for r in rows if r["arm"] == a]) for a in arms]
    if len(arms) > 1:
        best: dict = {}
        for a in reversed(arms):  # ARMS lists release first, so it is written last and wins
            best.update({(r["song"], r["instrument"]): r for r in rows if r["arm"] == a})
        views.insert(0, ("per song", list(best.values())))
    out = []
    for view, rows_v, inst in [
        (v, rs, i) for v, rs in views for i in ("drums", "guitar", "bass", "vocals")
    ]:
        pool = [
            r
            for r in rows_v
            if r["instrument"] == inst
            and r.get("in_envelope", True)
            and r.get("strum")
            and (
                r.get("leakage_tag") == "strum-holdout"
                or (r.get("leakage_tag") == "unknown" and r.get("artist_in_strum_train") is False)
            )
        ]
        for label, sel in (
            ("holdout + unknown", pool),
            ("holdout only", [r for r in pool if r.get("leakage_tag") == "strum-holdout"]),
        ):
            if not sel or (label == "holdout only" and len(sel) < 8):
                continue
            counts = [r["strum"] for r in sel]
            ours = st.bootstrap_pooled(counts)
            head = st.bootstrap_mean(_vals(sel, _g("onset", "50", "f1")))
            pub = published.get(inst)
            out.append(
                {
                    "instrument": inst,
                    "arm": view,
                    "set": label,
                    "n": len(sel),
                    "n_holdout": sum(r.get("leakage_tag") == "strum-holdout" for r in sel),
                    "n_unknown": sum(r.get("leakage_tag") == "unknown" for r in sel),
                    "ours_strum_method": ours,
                    "pooled_f1": pooled_f1(counts),
                    "strum_published": pub,
                    "pass": (pub <= ours["hi"])
                    if (pub is not None and ours["hi"] is not None)
                    else None,
                    "ours_headline": head,
                }
            )
    return out


def t3_offsets(rows: Sequence[dict]) -> list[dict]:
    out = []
    for r in rows:
        if r["instrument"] not in ("drums", "guitar", "bass"):
            continue
        o, sc = r.get("offset") or {}, r.get("score") or {}
        if not sc.get("scored"):
            continue
        s = sc.get("searched") or {}
        a = o.get("a")
        clock = o.get("clock_s") or 0.0  # the searched offset is relative to a registered clock
        out.append(
            {
                "song": r["song"],
                "instrument": r["instrument"],
                "arm": r["arm"],
                "a_ms": None if a is None else a * 1000,
                "source": o.get("source"),
                "offset_signal": o.get("source"),
                "flags": o.get("flags", []),
                "reasons": o.get("reasons", []),
                "residual_ms": _ms(o.get("residual_median_s")),
                "spread_ms": _ms(o.get("window_spread_s")),
                "method_gap_ms": _ms(o.get("method_gap_s")),
                "signal_dependence_ms": _ms(o.get("signal_dependence_s")),
                "searched_ms": _ms(s.get("offset_s")),
                "abs_delta_ms": None
                if a is None or s.get("offset_s") is None
                else abs(s["offset_s"] + a - clock) * 1000,
                "edge": [f for f in s.get("flags", []) if f == "search_edge"],
                "f1_at_0": sc.get("f1_at_0"),
                "f1_indep": _get(sc, "onset", "50", "f1"),
                "f1_searched": s.get("f1"),
                "search_gain": s.get("gain"),
                "pm25_sensitive": "pm25_sensitive" in o.get("flags", []),
            }
        )
    return out


def drift_check_weak_parts(rows: Sequence[dict]) -> list[dict]:
    """Parts whose accepted offset carries `drift_check_weak` (sparse part, < 96 hits). Empty when none."""
    return [
        {"song": r["song"], "instrument": r["instrument"], "arm": r["arm"]}
        for r in rows
        if "drift_check_weak" in ((r.get("offset") or {}).get("flags") or [])
    ]


def _ms(x):
    return None if x is None else x * 1000


def t4_drums(rows: Sequence[dict]) -> list[dict]:
    out = []
    for arm in ARMS:
        sel = [
            r
            for r in _scored(rows)
            if r["instrument"] == "drums" and r["arm"] == arm and _has_offset(r)
        ]
        sel = [r for r in sel if not r["score"].get("five_lane")]
        if not sel:
            continue
        pro = [r for r in sel if r["score"].get("ktsc")]
        cell = lambda getter, rs=sel: st.bootstrap_mean(_vals(rs, getter))
        out.append(
            {
                "arm": arm,
                "n": len(sel),
                "lanes": {n: cell(_g("per_lane", k, "f1")) for k, n in
                          (("0", "kick"), ("1", "snare"), ("2", "yellow"), ("3", "blue"), ("4", "green"))},
                "lane_acc": cell(_g("lane_accuracy", "value")),
                "ktsc": {k: st.bootstrap_mean(_vals(pro, _g("ktsc", k, "f1"))) for k in "KSTC"},
                "tom_cym": st.bootstrap_mean(_vals(pro, _g("tom_cymbal", "accuracy"))),
                "n_pro": len(pro),
            }
        )  # fmt: skip
    return out


#: R31a lane diagnostics shown in T5b, in column order
LANE_COLUMNS = {
    "lane_null": "Shuffled-lane null",
    "lane_lift": "Lift over null",
    "one_stage": "One-stage acc",
    "within_one": "Within 1 lane",
    "best_shift_accuracy": "Best-shift acc (one-stage)",
    "spearman": "Spearman",
    "lane_share_l1": "Lane-share L1",
    "open_recall": "Open recall",
}


def t5_fret(rows: Sequence[dict]) -> list[dict]:
    out = []
    for inst in ("guitar", "bass", "keys"):
        for arm in ARMS:
            sel = [
                r
                for r in _scored(rows)
                if r["instrument"] == inst and r["arm"] == arm and _has_offset(r)
            ]
            if not sel:
                continue
            cell = lambda getter, rs=sel: st.bootstrap_mean(_vals(rs, getter))
            lanes = {
                n: cell(_g("per_lane", k, "f1"))
                for k, n in (
                    ("0", "G"),
                    ("1", "R"),
                    ("2", "Y"),
                    ("3", "B"),
                    ("4", "O"),
                    ("7", "Open"),
                )
            }
            out.append(
                {
                    "instrument": inst,
                    "arm": arm,
                    "n": len(sel),
                    "blocked": KEYS_GATE_NOTE if inst == "keys" and len(sel) < MIN_N_KEYS else None,
                    "lanes": lanes,
                    "lane_acc": cell(_g("lane_accuracy", "value")),
                    "direction": cell(_g("direction", "agreement")),
                    "direction_chance": cell(_g("direction", "chance")),
                    "chord": cell(_g("chord", "agreement")),
                    "sustain_f1": cell(_g("sustain", "tap_f1", "f1")),
                    "len_within": cell(_g("sustain", "length_within")),
                    "iou": cell(_g("sustain", "iou")),
                    **{k: cell(_g("lane_stats", k)) for k in LANE_COLUMNS},
                }
            )
    return out


def t6_vocals(rows: Sequence[dict]) -> list[dict]:
    out = []
    for arm in ARMS:
        sel = [
            r for r in rows if r["instrument"] == "vocals" and r["arm"] == arm and r.get("vocals")
        ]
        if not sel:
            continue

        def v(*p, sel=sel):
            return st.bootstrap_mean(_vals(sel, lambda row, p=p: _get(row["vocals"], *p)))

        out.append(
            {
                "arm": arm,
                "n": len(sel),
                "conp": v("conp", "f1"),
                "conp_folded": v("conp_folded", "f1"),
                "con100": v("con100", "f1"),
                "pitchless": v("pitchless_agreement"),
                "phrase_f1": v("phrase_f1", "f1"),
                "word_err_ms": st.bootstrap_mean(
                    _vals(sel, lambda r: None if _get(r["vocals"], "word_mean_abs_err_s") is None
                          else r["vocals"]["word_mean_abs_err_s"] * 1000)
                ),
                "share_03": v("word_share_within"),
                "words_aligned": v("words_aligned_share"),
            }
        )  # fmt: skip
    return out


def t7_regression(
    rows: Sequence[dict],
    baseline: dict | None,
    noise: Mapping[str, Mapping[str, float]] | None = None,
) -> list[dict]:
    """Verdict per instrument and metric. Gated instruments (drums, guitar) can fail the bench; the rest warn."""
    if not baseline:
        return []
    noise = noise or {}
    out = []
    for inst in INSTRUMENTS:
        base_i = baseline.get("scores", {}).get(inst)
        if not base_i:
            continue
        for name, (getter, hib, unit) in metric_getters().items():
            if hib is None or name not in base_i:
                continue
            new = {
                r["song"]: getter(r)
                for r in rows
                if r["instrument"] == inst and getter(r) is not None
            }
            f = (noise.get(inst) or {}).get(name, 0.0)
            v = st.verdict(new, base_i[name], noise_f=f, point=st.POINT[unit], higher_is_better=hib)
            gate = name in ("onset_f1_50", "lane_f1_50", "median_abs_ms") and inst in GATED
            out.append({"instrument": inst, "metric": name, "gated": gate, **v,
                        "baseline_mean": sum(base_i[name].values()) / max(len(base_i[name]), 1)})  # fmt: skip
    return out


def baseline_scores(rows: Sequence[dict]) -> dict:
    """`scores[instrument][metric][song] = value`, the shape `eval_stats.accept_baseline` stores."""
    out: dict = {}
    for inst in INSTRUMENTS:
        sel = [r for r in rows if r["instrument"] == inst]
        for name, (getter, hib, _) in metric_getters().items():
            vals = {r["song"]: getter(r) for r in sel if getter(r) is not None}
            if vals:
                out.setdefault(inst, {})[name] = vals
    return out


def bench_fails(t7: Sequence[dict]) -> bool:
    return any(v["gated"] and v["verdict"] == "regression" for v in t7)


# ── provenance, locked runs, controls ───────────────────────────────────────────


def _git(args: Sequence[str], cwd: Path) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return ""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def provenance(
    *,
    set_name: str,
    manifest_sha256: str | None,
    arms: Sequence[str],
    cache: Mapping[str, str],
    extra: Mapping | None = None,
) -> dict:
    """The run header (R4 section 10). Model checkpoints, adapter versions and CUDA data come in `extra`
    (they live in the analysis files); `missing_provenance` lists required fields that are empty."""
    from t2.overrides.align import ALIGNER_VERSION

    root = repo_root()
    lock = root / "engine" / "uv.lock"
    prov = {
        "report_schema": SCHEMA,
        "protocol": PROTOCOL,
        "protocol_commit": _git(["log", "-1", "--format=%H", "--", "tasks/findings/R4.md"], root)
        or None,
        "t2_commit": _git(["rev-parse", "HEAD"], root) or None,
        "dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"], root)),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root) or None,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "cpu": platform.processor()},
        "python": sys.version.split()[0],
        "uv_lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "strum_commit": _git(["rev-parse", "HEAD"], root / "vendor" / "strum") or None,
        "aligner_version": ALIGNER_VERSION,
        "bootstrap": {"B": st.B, "seed": st.SEED},
        "set": set_name,
        "manifest_sha256": manifest_sha256,
        "arms": list(arms),
        "cache": dict(cache),
    }
    prov.update(extra or {})
    need = [k for k in REQUIRED_PROVENANCE if k != "manifest_sha256" or set_name == "locked"]
    prov["missing_provenance"] = [k for k in need if prov.get(k) in (None, "", [], {})]
    return prov


class LockedRunLog:
    """Append-only JSON-lines log of locked runs (`T2_DATA/bench/locked-runs.jsonl`), R4 section 6.2."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [
            json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()
        ]

    def start(self, entry: dict) -> dict:
        """Validate and append. Refuses without `purpose` and `decision_rule`, a second rerun, or a rerun with no
        reason. Returns the entry as written."""
        for k in ("purpose", "decision_rule", "benchmark", "manifest_sha256", "run_id"):
            if not entry.get(k):
                raise ValueError(f"locked run refused: {k} is required")
        if entry.get("written_before_run") is not True:
            raise ValueError("locked run refused: the decision rule must be written before the run")
        prior = [
            e
            for e in self.entries()
            if e.get("manifest_sha256") == entry["manifest_sha256"]
            and e.get("benchmark") == entry["benchmark"]
        ]
        same_milestone = [e for e in prior if e.get("milestone") == entry.get("milestone")]
        if same_milestone:
            if not entry.get("rerun_of") or not entry.get("rerun_reason"):
                raise ValueError(
                    "locked run refused: a locked run already exists for this milestone"
                )
            if any(e.get("rerun_of") for e in same_milestone):
                raise ValueError("locked run refused: the one allowed repeat is already used")
        row = {
            **entry,
            "protocol": PROTOCOL,
            "set": "locked",
            "prior_locked_runs_on_set": len(prior),
        }
        row.setdefault("date_utc", datetime.now(UTC).isoformat(timespec="seconds"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return row


def run_controls(mix_checks: Sequence[dict] = (), mutation_suite: bool | None = None) -> list[dict]:
    """T9 validity controls (R4 section 8): self = 1.000, a 40 ms chart shift recovered by the aligner within
    2 ms, summed-mix clock lag 0 samples, mutation suite green. Any failure makes the run invalid."""
    import random

    import numpy as np

    from t2.bench.canon import Gem, from_gems
    from t2.bench.eval_v2 import score_part
    from t2.overrides.align import SR, estimate_offset

    rng = random.Random(1)
    t = 1.0
    gems = []
    while t < 120:
        gems.append(Gem(t, rng.randrange(5), None, t))
        t += rng.uniform(0.3, 0.7)
    ref = from_gems("guitar", gems)
    res = score_part(ref, from_gems("guitar", gems), 0.0)
    self_ok = all(
        res["onset"][k]["f1"] == 1.0 and res["lane_correct"][k]["f1"] == 1.0 for k in res["onset"]
    )
    nrng = np.random.default_rng(2)
    times = [g.time for g in gems]
    y = np.zeros(int((times[-1] + 3) * SR), dtype=np.float32)
    for x in times:
        i = round((x + 0.040) * SR)
        y[i : i + 400] += (nrng.normal(0, 1, 400) * np.hanning(400)).astype(np.float32)
    got = estimate_offset(times, y).offset_s
    # the aligner has a small fixed bias on synthetic bursts: judge the recovery of a *change* of 40 ms
    base = estimate_offset(times, np.roll(y, -int(0.040 * SR))).offset_s
    err = abs((got - base) - 0.040) * 1000
    out = [
        {"check": "self = 1.000 on every onset and lane F1", "expected": "1.000", "got": res["onset"]["50"]["f1"], "pass": self_ok},
        {"check": "40 ms chart shift recovered by the aligner", "expected": "within 2 ms", "got": f"{err:.2f} ms", "pass": err <= 2.0},
    ]  # fmt: skip
    for c in mix_checks:
        out.append({"check": f"summed mix clock: {Path(c['mix']).name}", "expected": "lag 0 samples",
                    "got": f"{c['lag_samples']} samples", "pass": c["lag_samples"] == 0})  # fmt: skip
    if mutation_suite is not None:
        out.append({"check": "mutation suite", "expected": "green", "got": "green" if mutation_suite else "red", "pass": mutation_suite})  # fmt: skip
    return out


def run_mutation_suite() -> bool:
    import pytest

    here = Path(__file__).resolve().parents[2] / "tests" / "unit" / "test_metric_mutations.py"
    return pytest.main(["-q", "-p", "no:cacheprovider", str(here)]) == 0


# ── assemble and write ──────────────────────────────────────────────────────────


def build_report(
    rows: Sequence[dict],
    prov: Mapping,
    controls: Sequence[dict],
    *,
    baseline: dict | None = None,
    noise: Mapping | None = None,
    strum_published: Mapping[str, float] | None = None,
    locked_run: Mapping | None = None,
) -> dict:
    t1 = t1_headline(rows)
    t7 = t7_regression(rows, baseline, noise)
    valid = all(c["pass"] for c in controls) and not prov.get("missing_provenance")
    return {
        "header": dict(prov),
        "locked_run": dict(locked_run) if locked_run else None,
        "T0": {
            "valid": valid,
            "controls_pass": all(c["pass"] for c in controls),
            "provenance_complete": not prov.get("missing_provenance"),
            "headline_blocked": [f"{r['instrument']}/{r['arm']}" for r in t1 if r["blocked"]],
            "n_songs": len({r["song"] for r in rows}),
            "bench_fails": bench_fails(t7),
        },
        "T1": t1,
        "T1_envelope": t1_envelope(rows),
        "T2": t2_strum(rows, strum_published),
        "T3": t3_offsets(rows),
        "drift_check_weak": drift_check_weak_parts(rows),
        "T4": t4_drums(rows),
        "T5": t5_fret(rows),
        "T6": t6_vocals(rows),
        "T7": t7,
        "T8": list(rows),
        "T9": list(controls),
        "footnotes": {"strum": STRUM_FOOTNOTE},
    }


def _table(head: Sequence[str], body: Sequence[Sequence]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join("-" if c is None else str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def _f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def render_markdown(rep: Mapping) -> str:
    h, t0 = rep["header"], rep["T0"]
    md = [f"# eval-v2 report ({h.get('set')})", ""]
    md += ["## T0 Run", _table(
        ["protocol", "commit", "dirty", "set", "manifest", "arms", "songs", "valid", "headline blocked", "bench fails"],
        [[h.get("protocol"), (h.get("t2_commit") or "")[:10], h.get("dirty"), h.get("set"),
          (h.get("manifest_sha256") or "")[:10], ",".join(h.get("arms", [])), t0["n_songs"], t0["valid"],
          ",".join(t0["headline_blocked"]) or "none", t0["bench_fails"]]]), ""]  # fmt: skip
    if h.get("missing_provenance"):
        md += [f"Missing provenance (run invalid): {', '.join(h['missing_provenance'])}", ""]
    if rep.get("locked_run"):
        md += ["Locked run: `" + json.dumps(rep["locked_run"]) + "`", ""]
    md += ["## T1 Headline (onset F1 at +-50 ms, independent offset)", _table(
        ["Instrument", "Arm", "Songs in/out env", "F1 +-50", "P +-50", "R +-50", "F1 +-25", "F1 +-100",
         "Lane F1 +-50", "Median abs e ms", "Bias ms", "No offset", "Gate"],
        [[r["instrument"], r["arm"], f"{r['songs_in_env']}/{r['songs_out_env']}",
          "BLOCKED" if r["blocked"] else fmt(r["onset_f1_50"]), fmt(r["p_50"]), fmt(r["r_50"]), fmt(r["f1_25"]),
          fmt(r["f1_100"]), fmt(r["lane_f1_50"]), fmt(r["median_abs_ms"], 1), fmt(r["bias_ms"], 1),
          r["no_offset"], r["gate"]] for r in rep["T1"]]), ""]  # fmt: skip
    if rep.get("T1_envelope"):
        md += ["## T1 by envelope (drum-stem RMS >= 0.018)", _table(
            ["Instrument", "Arm", "Envelope", "n", "F1 +-50", "Lane F1 +-50", "Median abs e ms"],
            [[r["instrument"], r["arm"], r["envelope"], r["n_scored"], fmt(r["onset_f1_50"]),
              fmt(r["lane_f1_50"]), fmt(r["median_abs_ms"], 1)] for r in rep["T1_envelope"]]), ""]  # fmt: skip
    md += ["## T2 STRUM comparison (AC9)", _table(
        ["Instrument", "Arm", "Set", "n (holdout/unknown)", "Ours, STRUM method (pooled, +-100, searched)",
         "STRUM published", "Pass (STRUM <= our upper bound)", "Ours, headline (+-50, independent)"],
        [[r["instrument"], r["arm"], r["set"], f"{r['n']} ({r['n_holdout']}/{r['n_unknown']})",
          "-" if r["pooled_f1"] is None else f"{r['pooled_f1']:.3f} [{_f(r['ours_strum_method']['lo'], 3)}, "
          f"{_f(r['ours_strum_method']['hi'], 3)}]", _f(r["strum_published"], 3), r["pass"],
          fmt(r["ours_headline"])] for r in rep["T2"]]), "", rep["footnotes"]["strum"], ""]  # fmt: skip
    md += ["## T3 Offsets", _table(
        ["Song", "Inst", "Arm", "a ms", "Signal", "Flags", "Resid ms", "Spread ms", "Gap ms", "Signal dep ms",
         "Searched ms", "|d| ms", "Edge", "F1@0", "F1@indep", "F1@searched", "Gain"],
        [[r["song"], r["instrument"], r["arm"], _f(r["a_ms"]), r["source"] or "unavailable",
          ",".join(r["flags"]) or "-", _f(r["residual_ms"]), _f(r["spread_ms"]), _f(r["method_gap_ms"]),
          _f(r["signal_dependence_ms"]), _f(r["searched_ms"]), _f(r["abs_delta_ms"]),
          ",".join(r["edge"]) or "-", _f(r["f1_at_0"], 3), _f(r["f1_indep"], 3), _f(r["f1_searched"], 3),
          _f(r["search_gain"], 3)] for r in rep["T3"]]), ""]  # fmt: skip
    md += ["## drift_check_weak (sparse parts, < 96 hits; the 10 ms drift check is weak there)"]
    md += [
        f"- {r['song']} / {r['instrument']} / {r['arm']}" for r in rep.get("drift_check_weak", [])
    ] or ["none"]
    md += [""]
    md += ["## T4 Drum lanes", _table(
        ["Arm", "Kick", "Snare", "Yellow", "Blue", "Green", "Lane acc", "K", "S", "T", "C", "Tom/cym acc (n pro)"],
        [[r["arm"], *[fmt(r["lanes"][k]) for k in ("kick", "snare", "yellow", "blue", "green")], fmt(r["lane_acc"]),
          *[fmt(r["ktsc"][k]) for k in "KSTC"], f"{fmt(r['tom_cym'])} ({r['n_pro']})"] for r in rep["T4"]]), ""]  # fmt: skip
    md += ["## T5 Five-fret lanes", _table(
        ["Instrument", "Arm", "G", "R", "Y", "B", "O", "Open", "Lane acc", "Direction (chance)", "Chord",
         "Sustain-vs-tap F1", "Len within 1/16", "IoU"],
        [[r["instrument"], r["arm"], *[(r["blocked"] if r["blocked"] else fmt(r["lanes"][k]))
                                       for k in ("G", "R", "Y", "B", "O", "Open")],
          fmt(r["lane_acc"]), f"{fmt(r['direction'])} ({_f(r['direction_chance']['mean'], 2)})", fmt(r["chord"]),
          fmt(r["sustain_f1"]), fmt(r["len_within"]), fmt(r["iou"])] for r in rep["T5"]]), ""]  # fmt: skip
    md += ["## T5b Lane diagnostics (R31a; lane acc in T5 is read against the null)", _table(
        ["Instrument", "Arm", *LANE_COLUMNS.values()],
        [[r["instrument"], r["arm"], *[fmt(r[k]) for k in LANE_COLUMNS]] for r in rep["T5"]]), ""]  # fmt: skip
    md += ["## T6 Vocals", _table(
        ["Arm", "COnP", "COnP folded", "COn +-100", "Pitchless agr", "Phrase F1", "Word err ms", "<=0.3 s", "Aligned"],
        [[r["arm"], fmt(r["conp"]), fmt(r["conp_folded"]), fmt(r["con100"]), fmt(r["pitchless"]),
          fmt(r["phrase_f1"]), fmt(r["word_err_ms"], 1), fmt(r["share_03"]), fmt(r["words_aligned"])]
         for r in rep["T6"]]), ""]  # fmt: skip
    if rep["T7"]:
        md += ["## T7 Regression vs baseline", _table(
            ["Instrument", "Metric", "Gated", "Baseline", "Mean delta [CI]", "Songs down", "F", "T", "MDE", "Verdict"],
            [[r["instrument"], r["metric"], r["gated"], _f(r["baseline_mean"], 3), (
                f"{_f(r.get('mean_delta'), 3)} [{_f((r.get('ci') or (None, None))[0], 3)}, "
                f"{_f((r.get('ci') or (None, None))[1], 3)}]"), _f(r.get("songs_down"), 2), _f(r.get("F"), 3),
              _f(r.get("T"), 3), _f(r.get("MDE"), 3), r["verdict"]] for r in rep["T7"]]), ""]  # fmt: skip
    md += [
        "## T9 Controls and mutations",
        _table(
            ["Check", "Expected", "Got", "Pass"],
            [[c["check"], c["expected"], c["got"], c["pass"]] for c in rep["T9"]],
        ),
        "",
    ]
    md += ["T8 (per-song values) is in report.json."]
    return "\n".join(md)


def write_report(rep: Mapping, out_dir: Path) -> dict:
    """`report.json` and `report.md`; returns their paths and the report sha256."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    js = json.dumps(rep, indent=1, default=str)
    (out_dir / "report.json").write_text(js, encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown(rep), encoding="utf-8")
    return {"json": str(out_dir / "report.json"), "md": str(out_dir / "report.md"),
            "sha256": hashlib.sha256(js.encode()).hexdigest()}  # fmt: skip
