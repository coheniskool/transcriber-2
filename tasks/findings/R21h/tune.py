"""R21h threshold sweep, DEV SONGS ONLY (R20.md section 4).

cd engine; PYTHONPATH=. python ../tasks/findings/R21h/tune.py OUT.json

Every tried value is recorded. DEV-TUNED values must be re-confirmed on R13's locked set before R22
decides. Nothing here reads locked data. The per-arm context (reference beats, span, beats) is built
once with the same code as `t2 bench tempo` (protocol span), then only the method is re-run.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from t2.bench import tempo_bench as B
from t2.bench import tempo_metrics as M
from t2.tempo import reconcile
from t2.tempo.beatmap import DEFAULT as BM
from t2.tempo.refit import RefitSettings

RUNS = [Path(r"F:\transcriber-2\out\r6"), Path(r"F:\transcriber-2\out\t13d")]
CHARTS = Path(r"M:\_Organized\Songs")
OFFSETS = Path(r"F:\transcriber-2\out\r21h\tempo-dev\offsets.json")
CACHE = Path(r"F:\transcriber-2\out\r21h\tempo-dev\onsets")


def contexts():
    offsets = json.loads(OFFSETS.read_text())
    out = []
    for arm, slug, chart_name, d in B.discover(RUNS, dict(B.DEV_SONGS)):
        if chart_name is None:
            continue
        folder = CHARTS / chart_name
        af = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
        tm = B.chart_tempo(folder)
        off = offsets[str(folder)]["offset_s"]
        n_lo, n_hi = B.chart_note_extent(folder)
        lo, hi = n_lo + off, n_hi + off
        ae = B.audio_duration(d)
        if ae is not None:
            hi = min(hi, ae)
        ref = B.chart_beats(tm, hi + 5, off)
        tv = af["song"]["tempo"]["value"]
        st = af["song"]["tempo"]["by"]["settings"]
        grid = reconcile.StrumGrid(
            tempo_bpm=float(st["strum_bpm"]),
            phase_offset_ms=float(st["strum_phase_ms"]),
            tempo_events=tuple((t["time"], t["bpm"]) for t in tv["tempos"][1:]),
        )
        out.append(
            {"arm": arm, "slug": slug, "run": d, "af": af, "lo": lo, "hi": hi, "ref": ref,
             "beats": B._beats_from_analysis(tv["beats"]), "grid": grid, "audio_end": ae or hi}
        )  # fmt: skip
    return out


def score(ctxs, method, **kw):
    rows, fs, ov, bad = [], 0.0, 0.0, 0.0
    for c in ctxs:
        if method == "beatmap":
            ln, review, _, _bm = B._beatmap_lines(
                c["beats"], c["audio_end"], c["hi"] + 5, settings=kw.get("bm"), strum=c["grid"]
            )
        else:
            _l, _r, _w, bmo = B._beatmap_lines(c["beats"], c["audio_end"], c["hi"] + 5)
            ln, review, why = B._refit_lines(bmo, c["af"], c["run"], c["hi"] + 5, CACHE, kw["rf"])
        ln = np.asarray(ln)
        m = M.beat_metrics(ln, c["ref"], c["lo"], c["hi"])
        f = M.flag_scores(review, M.bad_spans(c["ref"], ln, c["lo"], c["hi"]), c["lo"], c["hi"])["all"]
        fs += f["flagged_s"]
        ov += f["overlap_s"]
        bad += f["bad_s"]
        rows.append((c["slug"], m))
    n = len(rows)
    return {
        "arms": n,
        "hit35": round(sum(m["hit35"] for _, m in rows) / n, 4),
        "prec35": round(sum(m["prec35"] for _, m in rows) / n, 4),
        "worst10": round(sum(m["worst10_hit35"] for _, m in rows) / n, 4),
        "oct_s": sum(m["windows_octave_wrong"] for _, m in rows),
        "oct_arms_not_ok": sum(m["octave"] != "ok" for _, m in rows),
        "songs_oct_ge30s": len({s for s, m in rows if m["windows_octave_wrong"] >= 30}),
        "flag_precision": round(ov / fs, 3) if fs else None,
        "flag_recall": round(ov / bad, 3) if bad else None,
        "flagged_s": round(fs, 1),
        "bad_s": round(bad, 1),
    }


def main(out):
    ctxs = contexts()
    res = {}

    def rec(key, method, **kw):
        res[key] = score(ctxs, method, **kw)
        print(key, res[key], flush=True)
        Path(out).write_text(json.dumps(res, indent=1))

    for me in (10.0, 15.0, 20.0, 30.0, 40.0):
        for ms in (2.0, 4.0, 6.0, 8.0, 12.0):
            rec(f"beatmap max_err_ms={me} min_switch_s={ms}", "beatmap",
                bm=replace(BM, max_err_ms=me, min_switch_s=ms))  # fmt: skip
    for a in (0.5, 0.6, 0.75, 0.85, 0.95):
        rec(f"beatmap ambiguous_share={a}", "beatmap", bm=replace(BM, ambiguous_share=a))
    base = RefitSettings()
    for f, vals in {
        "tol_ms": (15.0, 25.0, 35.0), "bpm_rel": (0.02, 0.03, 0.05),
        "max_seam_jump_ms": (20.0, 35.0, 60.0), "min_onsets": (8, 16, 32),
    }.items():  # fmt: skip
        for v in vals:
            rec(f"refit {f}={v}", "refit", rf=replace(base, **{f: v}))


def extend(out):
    """Second pass: the first grid's best beatmap values sat on its edge (max_err 10, min_switch 2)."""
    ctxs = contexts()
    res = {}
    for me, ms in ((5.0, 4.0), (7.5, 4.0), (5.0, 2.0), (7.5, 2.0), (10.0, 1.0), (10.0, 3.0), (20.0, 1.0), (20.0, 3.0)):
        res[f"beatmap max_err_ms={me} min_switch_s={ms}"] = score(ctxs, "beatmap", bm=replace(BM, max_err_ms=me, min_switch_s=ms))
        print(list(res)[-1], res[list(res)[-1]], flush=True)
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    (extend if len(sys.argv) > 2 and sys.argv[2] == "extend" else main)(sys.argv[1])
