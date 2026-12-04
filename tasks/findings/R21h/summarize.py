"""R21h: per-method headline tables from `t2 bench tempo` output.

python tasks/findings/R21h/summarize.py TEMPO-BENCH.json
"""

import json
import statistics as st
import sys

rows = [r for r in json.load(open(sys.argv[1])) if "blocked" not in r]
rows = [r for r in rows if r["offset_accepted"]]
METHODS = ("strum", "beat_this", "beatmap", "refit", "reference")
FLAGS = {"strum": "flags_vs_strum_truth", "beatmap": "flags_vs_beatmap_truth", "refit": "flags_vs_refit_truth"}

print(f"arms scored: {len(rows)}")
print("| method | arms | hit35 | prec35 | worst10 | octave s | arms octave!=ok | D4 songs (a or b) | (a) whole-song double/half | (b) >=30 s non-ok windows (any class) | flag P | flag R |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for k in METHODS:
    ms = [(r["slug"], r[k]) for r in rows if isinstance(r.get(k), dict) and "hit35" in r[k]]
    if not ms:
        continue
    n = len(ms)
    d4a = sorted({s for s, m in ms if m["octave"] in ("double", "half")})
    d4b = sorted({s for s, m in ms if m["windows_octave_wrong"] >= 30})
    d4 = sorted(set(d4a) | set(d4b))
    d4_other = sorted({s for s, m in ms if m["octave"] not in ("ok",)})
    fl = [r[FLAGS[k]]["all"] for r in rows if k in FLAGS and FLAGS[k] in r]
    fs, ov, bad = (sum(f[x] for f in fl) for x in ("flagged_s", "overlap_s", "bad_s"))
    fp = f"{ov / fs:.3f}" if fs else "-"
    fr = f"{ov / bad:.3f}" if bad else "-"
    print(
        f"| {k} | {n} | {sum(m['hit35'] for _, m in ms) / n:.3f} | {sum(m['prec35'] for _, m in ms) / n:.3f} "
        f"| {sum(m['worst10_hit35'] for _, m in ms) / n:.3f} | {sum(m['windows_octave_wrong'] for _, m in ms)} "
        f"| {sum(m['octave'] != 'ok' for _, m in ms)} | {len(d4)} | {len(d4a)} | {len(d4b)} | {fp if k in FLAGS else '-'} | {fr if k in FLAGS else '-'} |"
    )
    print(f"<!-- {k} D4 songs: a={d4a} b={d4b}; whole-song class not ok: {d4_other} -->")

print("\nper-song paired differences vs strum (hit35, arms averaged per song), SD of differences")
songs = sorted({r["slug"] for r in rows})
for k in ("beat_this", "beatmap", "refit"):
    diffs = []
    for s in songs:
        d = [r[k]["hit35"] - r["strum"]["hit35"] for r in rows if r["slug"] == s and isinstance(r.get(k), dict) and "hit35" in r[k]]
        if d:
            diffs.append(st.mean(d))
    if len(diffs) > 1:
        print(f"{k} - strum: n={len(diffs)} mean {st.mean(diffs):+.3f} sd {st.stdev(diffs):.3f}")
for a, b in (("beatmap", "beat_this"), ("refit", "beatmap")):
    diffs = []
    for s in songs:
        d = [
            r[a]["hit35"] - r[b]["hit35"]
            for r in rows
            if r["slug"] == s and isinstance(r.get(a), dict) and "hit35" in r[a] and isinstance(r.get(b), dict)
        ]
        if d:
            diffs.append(st.mean(d))
    if len(diffs) > 1:
        print(f"{a} - {b}: n={len(diffs)} mean {st.mean(diffs):+.3f} sd {st.stdev(diffs):.3f}")

print("\nD4 for the three STRUM octave songs (whole-song class, octave seconds, level bpm vs chart):")
for r in rows:
    if r["slug"].startswith(("blink", "kings", "garbage")):
        bi = r.get("beatmap_info", {})
        s, b, t = r["strum"], r.get("beatmap", {}), r["beat_this"]
        print(
            f"{r['arm']:5} {r['slug'][:12]:12} chart {r['chart_bpm_median']:7.2f} strum {r['strum_bpm']:7.2f} "
            f"({s['octave']},{s['windows_octave_wrong']}s) beat_this ({t['octave']},{t['windows_octave_wrong']}s) "
            f"D1 level {bi.get('level_bpm')} ({b.get('octave')},{b.get('windows_octave_wrong')}s)"
        )
