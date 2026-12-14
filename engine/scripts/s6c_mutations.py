"""S6c: run the mutation harness (AC-S4) over every published and mined rule and scan-chart. CPU only.

    python scripts/s6c_mutations.py [--mined mined.yaml] [--scan-tools <checkout>/tools/scan] [--out DIR]

`--scan-tools` is a `tools/scan` folder with `npm ci` done (a worktree has none). Exit 1 on any miss.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import yaml

from t2 import config
from t2.charts import scan
from t2.style import mutation_harness, mutations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mined", type=Path, help="default: T2_DATA/style/mining/mined.yaml")
    ap.add_argument("--scan-tools", type=Path, help="default: this checkout's tools/scan")
    ap.add_argument("--out", type=Path, help="default: T2_DATA/out/s6c")
    args = ap.parse_args(argv)
    if args.scan_tools:
        scan.TOOLS_DIR = args.scan_tools.resolve()
    mined = args.mined or config.data_root() / "style" / "mining" / "mined.yaml"
    out = args.out or config.data_root() / "out" / "s6c"
    records = yaml.safe_load(mined.read_text(encoding="utf-8"))["rules"]
    spec = mutations.load_spec()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        result = {
            "published": mutation_harness.run_published(spec, work / "p"),
            "mined": mutation_harness.run_mined(records, spec, work / "m"),
            "scan": mutation_harness.run_scan(spec, work / "s"),
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "mutations.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out / "mutations.md").write_text(mutation_harness.markdown(result), encoding="utf-8")
    summary = mutation_harness.summarise(result)
    print(json.dumps(summary), f"-> {out}")
    return 0 if all(v["total"] == v["caught"] for v in summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
