"""R18b-run item 4, part 2: per-lane audio band profile at placed onsets, and the lead-in trim test.

(a) For each chart hit, the onset of the own stem nearest the warp's prediction (within 60 ms) and the
band profile there; reported as the mean low/mid/high share per main lane and the share of events whose
strongest band is the lane's expected band, inside the sections the follow reports as covered (placement
>= 0.8) only. If a lane's profile is flat or crossed, the chart's lanes carry no band information.
(b) Stairway only: the same chart and stem with the silent lead-in removed from both (tab shifted by its
first hit minus 2 s; stem cut from the same point); kappa before and after.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from r18b_null_run import SONGS, _chart_ref


def profile(sg: str, s) -> dict:
    from t2.overrides.follow.api import _load_stem, _stem_onsets, follow_tab
    from t2.overrides.follow.events import tab_events
    from t2.overrides.follow.features import audio_features_with_evidence, onset_evidence
    from t2.overrides.follow.match import expected_vector

    ref = _chart_ref(sg)
    stem = SONGS / sg / "drums.opus"
    y = _load_stem(stem, s)
    feats = audio_features_with_evidence(y, "drums", s)
    on = _stem_onsets(y, s.sr)
    r = follow_tab({"drums": ref}, {"drums": stem}, {"drums": None}, s)
    ev = tab_events(ref.track, s.cluster_s)
    pred = np.asarray(r.warp(np.array([e.score_s for e in ev])))
    cov_audio = [
        (a, b)
        for sec in r.parts["drums"].metrics.sections
        if sec.events >= 4 and sec.placement >= 0.8
        for a, b in [
            tuple(float(v) for v in r.warp(np.array([sec.score_start_s, sec.score_end_s])))
        ]
    ]
    rows: dict[str, list] = {}
    n_in = 0
    for e, p in zip(ev, pred, strict=True):
        if not any(a <= p <= b for a, b in cov_audio):
            continue
        n_in += 1
        j = int(np.argmin(np.abs(on - p)))
        if abs(on[j] - p) > 0.06:
            continue
        prof = onset_evidence(feats[2], float(on[j]), "drums")
        ex = int(np.argmax(expected_vector(e, "drums")))
        key = "+".join(str(x) for x in e.lanes)
        rows.setdefault(key, []).append((ex, prof))
    out = {}
    for key, lst in sorted(rows.items(), key=lambda kv: -len(kv[1]))[:6]:
        P = np.array([p for _, p in lst])
        ex = lst[0][0]
        out[key] = {
            "n": len(lst),
            "expected_band": ["low", "mid", "high"][ex],
            "mean_profile_low_mid_high": [round(float(v), 2) for v in P.mean(axis=0)],
            "argmax_is_expected": round(float(np.mean(np.argmax(P, axis=1) == ex)), 2),
        }
    return {"events_in_covered_sections": n_in, "lanes": out}


def trim_test(sg: str, out_dir: Path, s) -> dict:
    from t2.overrides.follow.api import follow_tab
    from t2.overrides.tab import TabRef

    ref = _chart_ref(sg)
    stem = SONGS / sg / "drums.opus"
    first = min(h.time for h in ref.track.hits)
    cut = max(0.0, first - 2.0)
    from t2.overrides.align import load_mono

    y = load_mono(stem, s.sr)
    wav = out_dir / "trim_stem.wav"
    sf.write(str(wav), y[int(cut * s.sr) :], s.sr)
    hits = [dataclasses.replace(h, time=h.time - cut) for h in ref.track.hits]
    ref2 = TabRef(dataclasses.replace(ref.track, hits=hits), ref.path, ref.kind, ref.title)
    r = follow_tab({"drums": ref2}, {"drums": wav}, {"drums": None}, s)
    m = r.parts["drums"].metrics
    return {
        "cut_s": round(cut, 1),
        "kappa": round(m.kappa, 3),
        "placement": round(m.placement, 3),
        "agreement": {k: round(v, 3) for k, v in m.agreement.items()},
        "chance": round(m.chance, 3),
        "section_coverage": round(m.section_coverage, 3),
    }


def main(out: Path) -> None:
    from t2.overrides.follow.settings import FollowSettings

    s = FollowSettings(null_k=0)
    res = {}
    for sg in [
        "Led Zeppelin - Stairway To Heaven",
        "Coldplay - Viva la Vida",
        "Led Zeppelin - Black Dog",
    ]:
        res[sg] = {"profile": profile(sg, s)}
        print(sg, json.dumps(res[sg]["profile"])[:400], flush=True)
    res["Led Zeppelin - Stairway To Heaven"]["trim"] = trim_test(
        "Led Zeppelin - Stairway To Heaven", out.parent, s
    )
    print(res["Led Zeppelin - Stairway To Heaven"]["trim"], flush=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
