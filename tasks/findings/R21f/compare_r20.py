import json
import sys

ref = json.load(open(sys.argv[1]))
new = json.load(open(sys.argv[2]))
R = {(r["arm"], r["slug"]): r for r in ref if "blocked" not in r}
N = {(r["arm"], r["slug"]): r for r in new if "blocked" not in r}
print(len(R), len(N), set(R) ^ set(N))
skip = {"run", "offset", "methods", "span_mode", "audio_end_s", "offset_accepted", "drums_map",
        "flags_vs_beatmap_truth", "beatmap", "refit"}
bad = 0
n = 0


def cmp(a, b, path, top=False):
    global bad, n
    if isinstance(a, dict):
        for k in a:
            if top and k in skip:
                continue
            if k not in b:
                print("missing", path, k)
                bad += 1
                continue
            cmp(a[k], b[k], path + "/" + k)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        n += 1
        if abs(a - b) > 5e-4:
            print("DIFF", path, a, b)
            bad += 1
    else:
        n += 1
        if a != b:
            print("DIFF", path, a, b)
            bad += 1


for k in R:
    if k in N:
        cmp(R[k], N[k], str(k), True)
print("compared", n, "bad", bad)
