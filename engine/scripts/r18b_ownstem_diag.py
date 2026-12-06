"""R18b-run item 4: why do the Stairway To Heaven and Viva la Vida drum charts reach only kappa 0.24 / 0.22
against their own drum stems? Reports chart hit density, stem activity, the per-section follow table and the
global-offset aligner on the same pair. Dev data, CPU, null off (kappa only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from r18b_null_run import SONGS, _chart_ref


def main(songs: list[str], out: Path) -> None:
    from t2.overrides import align as align_mod
    from t2.overrides.follow.api import follow_tab
    from t2.overrides.follow.settings import FollowSettings

    res_all = {}
    for sg in songs:
        ref = _chart_ref(sg)
        stem = SONGS / sg / "drums.opus"
        y = align_mod.load_mono(stem, 22050)
        dur = len(y) / 22050
        hits = np.array(sorted(h.time for h in ref.track.hits))
        # stem activity per 10 s bin vs chart hits per 10 s bin
        rms = [
            float(np.sqrt(np.mean(y[int(a * 22050) : int((a + 10) * 22050)] ** 2) + 1e-12))
            for a in np.arange(0, dur, 10)
        ]
        hb = np.histogram(hits, bins=np.arange(0, dur + 10, 10))[0]
        row = {
            "song": sg,
            "dur_s": round(dur, 1),
            "chart_hits": len(hits),
            "chart_range_s": [round(float(hits[0]), 1), round(float(hits[-1]), 1)],
            "bins10s": [
                [int(a), int(h), round(r, 4)]
                for a, h, r in zip(range(0, int(dur) + 1, 10), hb, rms, strict=False)
            ],
        }
        s = FollowSettings(null_k=0)
        r = follow_tab({"drums": ref}, {"drums": stem}, {"drums": None}, s)
        pf = r.parts["drums"]
        m = pf.metrics
        if m is not None:
            row["follow"] = {
                "kappa": round(m.kappa, 3),
                "placement": round(m.placement, 3),
                "agreement": {k: round(v, 3) for k, v in m.agreement.items()},
                "chance": round(m.chance, 3),
                "section_coverage": round(m.section_coverage, 3),
                "diagnostics": m.diagnostics,
                "sections": [
                    {
                        "label": x.label,
                        "score_s": [round(x.score_start_s), round(x.score_end_s)],
                        "audio_s": [
                            round(float(v))
                            for v in r.warp(np.array([x.score_start_s, x.score_end_s]))
                        ],
                        "events": x.events,
                        "placement": round(x.placement, 2),
                        "agreement": round(x.agreement, 2),
                    }
                    for x in m.sections
                    if x.events >= 4
                ],
            }
        res_all[sg] = row
        print(sg, row.get("follow", {}).get("kappa"), flush=True)
    out.write_text(json.dumps(res_all, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(
        [
            "Led Zeppelin - Stairway To Heaven",
            "Coldplay - Viva la Vida",
            "Led Zeppelin - Black Dog",
        ],
        Path(sys.argv[1]),
    )
