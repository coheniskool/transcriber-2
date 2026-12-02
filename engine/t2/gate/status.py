"""Status assembly (R10 section 3): `not_gated`, `rejected`, `untestable`, `verified`, `screened`."""

from __future__ import annotations

from t2.gate.sync import FAIL, UNTESTABLE, CheckResult

REQUIRED = {
    "drums": ("sync", "phantom", "missing", "lanes", "hygiene"),
    "fret": ("sync", "phantom", "missing", "hygiene"),
}

#: failing code -> how to show its value
_DETAIL = {
    "sync_refused": lambda v: v.get("refusal", ""),
    "drift_jump": lambda v: f"dev_run={v.get('dev_run')} n_dev={v.get('n_dev')}",
    "drift_slope": lambda v: f"drift_total={v.get('drift_total')}ms",
    "window_refusals": lambda v: f"refused_share={v.get('refused_share')}",
    "phantom_share": lambda v: f"P={v.get('P')}",
    "phantom_run": lambda v: f"phantom_run={v.get('phantom_run')}s",
    "notes_over_silence": lambda v: f"silent_run={v.get('silent_run')}s",
    "missing_section": lambda v: f"U={v.get('U')}s",
    "sparse_section": lambda v: f"sparse_run={v.get('sparse_run')}s",
    "lanes_kick_snare": lambda v: f"auc_ks={v.get('auc_ks')} c_ks={v.get('c_ks')}",
    "lanes_cym_tom": lambda v: f"auc_ct={v.get('auc_ct')}",
    "three_hand": lambda v: f"three_hand={v.get('three_hand')}",
}


def detail(code: str, values: dict) -> str:
    fn = _DETAIL.get(code)
    return f"{code}[{fn(values)}]" if fn else code


def assemble(
    results: dict[str, CheckResult], kind: str, rating: str | None = None
) -> tuple[str, list[str], list[str]]:
    """(status, failing codes with values, untestable codes). `rating` is yes / no / unsure / None."""
    fails: list[str] = []
    for name, r in results.items():
        if r.status == FAIL:
            fails += [detail(c, r.values) for c in r.reasons]
    if rating == "no":
        fails.append("rating_no")
    unt: list[str] = []
    for name in REQUIRED[kind]:
        r = results.get(name)
        if r is not None and r.status == UNTESTABLE:
            unt += r.reasons
    if fails:
        return "rejected", fails, unt
    if unt:
        return "untestable", [], unt
    return ("verified" if rating == "yes" else "screened"), [], []
