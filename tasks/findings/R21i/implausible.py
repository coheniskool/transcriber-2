"""R21i: implausible-tempo counts and Kings and Queens octave seconds per method (dev arms).

cd engine; PYTHONPATH=. python ../tasks/findings/R21i/implausible.py tempo-bench.json
"""

import json
import sys

rows = [r for r in json.load(open(sys.argv[1])) if "blocked" not in r]
ms = ["strum", "beat_this", "baseline", "baseline_clamp", "beatmap", "beatmap_fixed"]
print("method | intervals (arms) | windows s (arms) | tempo events (arms) | lowest window BPM | highest")
for m in ms:
    imp = [r[m]["implausible"] for r in rows]
    print(
        m,
        "|",
        f"{sum(i['intervals'] for i in imp)} ({sum(i['intervals'] > 0 for i in imp)})",
        "|",
        f"{sum(i['windows'] for i in imp)} ({sum(i['windows'] > 0 for i in imp)})",
        "|",
        f"{sum(i['events'] for i in imp)} ({sum(i['events'] > 0 for i in imp)})",
        "|",
        min(i["min_bpm"] for i in imp),
        "|",
        max(i["max_bpm"] for i in imp),
    )
print("Kings and Queens octave seconds (windows not ok):")
for r in rows:
    if "kings" in r["slug"]:
        print(r["arm"], {m: r[m]["windows_octave_wrong"] for m in ms}, "run", r["eval_span_s"])
print("whole-song class per method (count not ok):", {m: sum(r[m]["octave"] != "ok" for r in rows) for m in ms})
print("rows where D1 'beatmap' has implausible events:")
for r in rows:
    i = r["beatmap"]["implausible"]
    if i["events"] or i["windows"]:
        print(" ", r["arm"], r["slug"], i)
print("baseline_clamp edits (dropped, filled):")
print(" ", [(r["slug"][:8], r["baseline_clamp_info"]["dropped"], r["baseline_clamp_info"]["filled"]) for r in rows])
