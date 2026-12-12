"""Run the gate on one (song, instrument) and assemble its row (R10 sections 2, 3)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from t2.gate.audiosig import AudioError, Signal, load_signal
from t2.gate.config import GATE_VERSION, Thresholds, load_thresholds
from t2.gate.events import ChartInfo, ChartReadError, Events, read_events
from t2.gate.hygiene import check_hygiene
from t2.gate.lanes import LaneFeatures, check_lanes, lane_features
from t2.gate.missing import check_missing
from t2.gate.phantom import check_phantom
from t2.gate.status import assemble
from t2.gate.sync import FAIL, UNTESTABLE, CheckResult, check_sync

FRET_INSTRUMENTS = ("guitar", "bass", "rhythm", "keys")
ROW_FIELDS = [
    "id", "instrument", "status", "fails", "untestable", "flags", "tier", "leakage_tag",
    "leakage_basis", "artist_in_strum_train", "rating_status", "gate_version", "thresholds_sha256",
    "sync_signal", "mix_only", "a_ms", "n_ok", "dev_run", "slope", "drift_total", "P",
    "phantom_run", "silent_run", "U", "sparse_run", "auc_ks", "auc_ct", "c_ks", "kick_stem",
    "aligner_version", "n_events", "seconds", "error", "scan_errors_other",
]  # fmt: skip


@dataclass
class Checks:
    results: dict[str, CheckResult]
    lane_feats: LaneFeatures | None = None
    a: float = 0.0
    notes: list[str] = field(default_factory=list)


def _downgrade(r: CheckResult, why: str) -> CheckResult:
    """A fail that rests on an offset the aligner did not accept cannot be trusted: untestable."""
    if r.status == FAIL:
        return CheckResult(UNTESTABLE, [f"{c}:{why}" for c in r.reasons], r.flags, r.values)
    return r


def run_checks(
    ev: Events,
    info: ChartInfo,
    sig: Signal,
    thr: Thresholds,
    *,
    scan=None,
    scan_error: str | None = None,
    lane_feats: LaneFeatures | None = None,
    charters: set[str] | None = None,
    share_max: float | None = None,
    fret_refusal_fails: bool | dict | None = None,
    a_override: float | None = None,
) -> Checks:
    """Checks 2 to 6 for one instrument. `share_max` overrides the phantom-share threshold (Q1 reports
    catches at several values); `lane_feats` lets a lane mutation reuse the band features."""
    res: dict[str, CheckResult] = {}
    sync = check_sync(ev, sig, thr["sync"], fret_refusal_fails=fret_refusal_fails)
    res["sync"] = sync
    a = float(sync.values.get("offset_s", 0.0))
    # an offset the aligner did not accept (refused as ambiguous, too few events, fret refusal) cannot
    # support fails elsewhere; an accepted offset whose drift could not be tested still can
    unreliable = sync.status == UNTESTABLE and not sync.values.get("offset_ok", True)
    if a_override is not None:  # mutation runs that do not move notes in time: the offset is known
        a, unreliable = a_override, False
    if sig.mix_only:
        res["phantom"] = CheckResult(UNTESTABLE, ["phantom_mix_only"], [], {})
        res["missing"] = CheckResult(UNTESTABLE, ["missing_mix_only"], [], {})
    else:
        ph = check_phantom(ev, a, sig, thr["phantom"], share_max=share_max)
        mi = check_missing(ev, a, sig, thr["missing"])
        res["phantom"] = _downgrade(ph, "offset_unaccepted") if unreliable else ph
        res["missing"] = _downgrade(mi, "offset_unaccepted") if unreliable else mi
    feats = lane_feats
    if ev.kind == "drums":
        if sig.mix_only:
            res["lanes"] = check_lanes(ev, LaneFeatures(None), thr["lanes"], pro=info.pro, mix_only=True)  # type: ignore[arg-type]
        else:
            if feats is None:
                feats = lane_features(ev, a, sig)
            ln = check_lanes(ev, feats, thr["lanes"], pro=info.pro)
            res["lanes"] = _downgrade(ln, "offset_unaccepted") if unreliable else ln
    res["hygiene"] = check_hygiene(
        ev, info, scan, thr["hygiene"], charters=charters, scan_error=scan_error
    )
    return Checks(res, feats, a)


def _flatten_values(results: dict[str, CheckResult]) -> dict:
    v: dict = {}
    for r in results.values():
        v.update({k: x for k, x in r.values.items() if x is not None})
    return v


def make_row(
    song: dict,
    instrument: str,
    status: str,
    fails: list[str],
    unt: list[str],
    results: dict[str, CheckResult] | None,
    *,
    tag: dict,
    thr: Thresholds,
    rating: str | None,
    n_events: int = 0,
    mix_only: bool = False,
    seconds: float = 0.0,
    error: str = "",
) -> dict:
    v = _flatten_values(results or {})
    flags = sorted({f for r in (results or {}).values() for f in r.flags})
    row = {
        "id": song["id"],
        "instrument": instrument,
        "status": status,
        "fails": ";".join(fails),
        "untestable": ";".join(unt),
        "flags": ";".join(flags),
        "tier": song.get("tier", ""),
        "leakage_tag": tag.get("tag", "unknown"),
        "leakage_basis": tag.get("basis", "not_in_r8"),
        "artist_in_strum_train": tag.get("artist_in_strum_train", ""),
        "rating_status": rating or "unrated",
        "gate_version": GATE_VERSION,
        "thresholds_sha256": thr.sha256,
        "mix_only": mix_only,
        "n_events": n_events,
        "seconds": round(seconds, 1),
        "error": error,
    }
    for k in ROW_FIELDS:
        if k in v and k not in row:
            row[k] = v[k]
    if "offset_s" in v:
        row["a_ms"] = round(float(v["offset_s"]) * 1000, 1)
    return {k: row.get(k, "") for k in ROW_FIELDS}


def gate_instrument(
    song: dict,
    instrument: str,
    thr: Thresholds,
    *,
    tag: dict,
    scan=None,
    scan_error: str | None = None,
    rating: str | None = None,
    charters: set[str] | None = None,
) -> dict:
    """One output row. Never raises: a failure to read becomes `untestable read_error`."""
    t0 = time.time()
    kw = {"tag": tag, "thr": thr, "rating": rating}
    if not song.get("match_pass"):
        return make_row(song, instrument, "not_gated", [], ["match_pass_false"], None, **kw)
    folder = Path(song["path"])
    try:
        ev, info = read_events(folder, instrument)
    except ChartReadError as e:
        return make_row(
            song, instrument, "untestable", [], ["read_error"], None, error=str(e), **kw
        )
    if len(ev) == 0:
        return make_row(song, instrument, "untestable", [], ["no_expert_events"], None, **kw)
    try:
        sig = load_signal(folder, instrument)
    except (AudioError, OSError, RuntimeError, ValueError) as e:
        return make_row(
            song, instrument, "untestable", [], ["audio_error"], None, error=str(e)[:200], **kw
        )
    if sig.mean_dbfs() <= thr["hygiene"]["silent_dbfs"]:
        return make_row(
            song, instrument, "not_gated", [], ["input_guard_silent"], None,
            n_events=len(ev), mix_only=sig.mix_only, **kw,
        )  # fmt: skip
    ck = run_checks(ev, info, sig, thr, scan=scan, scan_error=scan_error, charters=charters)
    status, fails, unt = assemble(ck.results, ev.kind, rating)
    row = make_row(
        song, instrument, status, fails, unt, ck.results, n_events=len(ev),
        mix_only=sig.mix_only, seconds=time.time() - t0, **kw,
    )  # fmt: skip
    if ck.lane_feats is not None and ck.lane_feats.kick_piece is not None:
        row["kick_stem"] = ck.lane_feats.kick_piece
    return row


def load_ratings(path: Path | None) -> dict[tuple[str, str], str]:
    """(song id, instrument) -> yes / no / unsure from `T2_DATA/ratings/*.csv` (columns id, instrument,
    trust). R12 has not produced the file yet: a missing folder means no ratings."""
    import csv

    out: dict[tuple[str, str], str] = {}
    if path is None or not Path(path).exists():
        return out
    files = [Path(path)] if Path(path).is_file() else sorted(Path(path).glob("*.csv"))
    for f in files:
        with f.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if {"id", "instrument", "trust"} <= set(r):
                    out[(r["id"], r["instrument"])] = r["trust"].strip().lower()
    return out


def dump(obj) -> str:
    return json.dumps(obj, default=str)


__all__ = ["ROW_FIELDS", "gate_instrument", "load_ratings", "load_thresholds", "run_checks"]
