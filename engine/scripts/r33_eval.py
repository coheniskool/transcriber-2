"""R33: offline check of `phantom.run_s.drums` 12 -> 18 s (gate-v3 proposal). Re-derives verdicts from stored values.
Run from engine/: PYTHONPATH=. .venv/Scripts/python.exe scripts/r33_eval.py"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import r13_calibrate as rc_mod
from t2.gate import calibrate
from t2.gate.config import load_thresholds

OUT = rc_mod.OUT
base = load_thresholds()
P = next(p for p in calibrate.DRUM_PARAMS if p.name == "phantom_run_s")
rated = rc_mod._attach(OUT)
muts = calibrate.mutation_rows(rc_mod.MUTATIONS)
res = {}
for v in (12, 14, 16, 18, 20):
    thr = calibrate.with_value(base, P, v)
    ok, problems = calibrate.mutation_ok(muts, thr, base)
    conf = calibrate.confusion(rated, thr)
    res[v] = {"mutation_ok": ok, "problems": problems, "damaged_all_rejected": conf["rule"]["all_damaged_rejected"],
              "trusted_rejected": [(t["code"], t["fails"]) for t in conf["trusted_rejected"]],
              "overall": conf["overall"], "rejected_codes": sorted(r["code"] for r in conf["rows"] if r["status"] == "rejected")}
    print(v, json.dumps({k: res[v][k] for k in ("mutation_ok", "problems", "damaged_all_rejected", "trusted_rejected", "overall")}, default=str))
print("rejected codes 12 vs 18 differ:", sorted(set(res[12]["rejected_codes"]) ^ set(res[18]["rejected_codes"])))
# whole gate-v2 population (drums rows): how many change status, and what do the newly passing ones look like
rows = [r for r in csv.DictReader(open(OUT / "chart-gate-v2.csv", encoding="utf-8")) if r["instrument"] == "drums" and not r["error"]]
flip = []
for r in rows:
    fails = [f for f in r["fails"].split(";") if f]
    if r["status"] == "rejected" and fails and all(f.startswith("phantom_run") for f in fails) and float(r["phantom_run"] or 0) < 18:
        flip.append((r["id"], r["phantom_run"], r["rating_status"], r["tier"]))
print("drums rows", len(rows), "rejected", sum(r["status"] == "rejected" for r in rows), "would flip at 18 (sole fail = phantom_run):", len(flip))
for f in flip: print("  ", f)
runs = sorted(float(r["phantom_run"]) for r in rows if r["phantom_run"] and 8 <= float(r["phantom_run"]) <= 30)
print("phantom_run values 8-30 s across population:", runs)
