"""T17a/T17d end-to-end check: one `t2 run` output to a Clone Hero folder, then the checks.

    python scripts/t17a_build.py RUN_OUT DEST [--all-parts] [--eighthnote-hopo] [--hopo-frequency N]
                                 [--scan-tools DIR]
                                 [--priors priors.json] [--big-rock-ending] [--chopt PATH]

Builds the guitar Expert chart (`--all-parts`: guitar, bass, drums, keys and vocals), exports the folder with `song_folder` (song.ini and
stems), adds the T17f gameplay structure when `--priors` is given, writes `notes.mid` with `midi_write`, re-reads it with S2's reader, runs the published rules on
the built and the re-read chart, and runs scan-chart. Prints a JSON summary and writes it next to DEST
(`<DEST>.build.json`), never inside the song folder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from t2.charts import scan as scan_mod
from t2.charts.builder import ChartSettings, build_chart, check_published, failing_by_severity
from t2.charts.drums import DrumsBuilder
from t2.charts.gameplay import GameplaySettings, add_gameplay, run_chopt
from t2.charts.guitar import GuitarBuilder, bass_builder, keys_builder
from t2.charts.lint import lint_into_report
from t2.charts.midi_notes import read_midi_chart
from t2.charts.midi_write import write_midi_chart
from t2.charts.scan import scan_chart_folder
from t2.charts.song_folder import write_song_folder
from t2.charts.vocals import VocalsBuilder
from t2.schema import io
from t2.style import gameplay as facts
from t2.style import priors


def events(track) -> tuple:
    """A track's charted events as tick tuples, for the round-trip comparison."""
    return (
        sorted((n.tick, n.tick_end, n.lane, n.kind, n.pitch, n.flags) for n in track.notes),
        sorted((h.tick, h.lane, h.cymbal) for h in track.hits),
        sorted((x.tick, x.text) for x in track.lyrics),
        sorted(
            (s.kind, s.tick, s.tick_end)
            for s in track.spans
            if s.kind in ("phrase", "star_power", "fill", "big_rock_ending")
        ),
    )


def compare_to_prior(chart, prior: dict, tempo: str) -> dict:
    """Each S4c gameplay fact of `chart` against the tempo slice's and the pooled p10-p90."""
    measured = facts.chart_facts(chart)
    out: dict = {}
    for part, values in (measured["parts"] | {"song": measured["song"]}).items():
        for name, value in values.items():
            if value is None or name == "has_bre" or part not in prior:
                continue
            row: dict = {"value": round(value, 3)}
            for label, dims in (("slice", {"tempo": tempo}), ("pooled", {})):
                stats = priors.lookup(prior[part], name, **dims)["stats"]
                if stats:
                    p10, p90 = stats[2], stats[-1]
                    row[label] = [p10, p90, p10 - 1e-3 <= value <= p90 + 1e-3]
            out[f"{part}.{name}"] = row
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_out", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--all-parts", action="store_true", help="bass, drums, keys and vocals too")
    ap.add_argument("--hopo-frequency", type=int)
    ap.add_argument("--eighthnote-hopo", action="store_true")
    ap.add_argument("--name", help="song.ini name when the analysis has no title")
    ap.add_argument("--artist", help="song.ini artist when the analysis has none")
    ap.add_argument(
        "--scan-tools", type=Path, help="tools/scan with node_modules (default: this checkout)"
    )
    ap.add_argument("--priors", type=Path, help="S4c priors.json: adds the gameplay structure")
    ap.add_argument("--big-rock-ending", action="store_true")
    ap.add_argument(
        "--chopt",
        type=Path,
        default=os.environ.get("T2_CHOPT"),
        help="CHOpt command line, not shipped (default: T2_CHOPT)",
    )
    args = ap.parse_args(argv)
    if args.scan_tools:
        scan_mod.TOOLS_DIR = args.scan_tools

    settings = ChartSettings(
        hopo_frequency=args.hopo_frequency, eighthnote_hopo=args.eighthnote_hopo
    )
    af = io.load(args.run_out / "analysis.json")
    builders = [GuitarBuilder()]
    if args.all_parts:
        builders += [bass_builder(), DrumsBuilder(), keys_builder(), VocalsBuilder()]
    chart, results = build_chart(af, builders, settings)
    prior = gameplay = None
    if args.priors:
        prior = json.loads(args.priors.read_text(encoding="utf-8"))["gameplay"]
        chart, gameplay = add_gameplay(
            chart, af, prior, GameplaySettings(big_rock_ending=args.big_rock_ending)
        )
    # name/artist only when given (None would drop the key)
    extra = {k: v for k, v in (("name", args.name), ("artist", args.artist)) if v}
    folder = write_song_folder(
        args.run_out, args.dest, extra=extra, chart=chart, **settings.ini_fields()
    )
    mid = args.dest / "notes.mid"
    write_midi_chart(chart, mid)
    reread = read_midi_chart(mid, settings.ini_strings())

    built_rules = check_published(chart)
    mid_rules = check_published(reread)
    scan = scan_chart_folder(args.dest)
    same = {
        t.part: (got := reread.track(t.part, t.difficulty)) is not None and events(t) == events(got)
        for t in chart.tracks
    }
    summary = {
        "run_out": str(args.run_out),
        "dest": str(args.dest),
        "ini": folder.ini,
        "audio": [a.name for a in folder.audio],
        "tempos": len(chart.tempo.tempos),
        "time_signatures": [
            (s.tick, s.numerator, s.denominator) for s in chart.tempo.time_signatures
        ],
        "parts": {
            r.part: {
                "log": r.log,
                "notes": r.notes,
                "flags": dict(Counter(f for s in r.flags for f in s.flags)),
            }
            for r in results
        },
        "midi_roundtrip_equal": same,
        "published_built": failing_by_severity(built_rules),
        "published_mid": failing_by_severity(mid_rules),
        "failing_rules_mid": [asdict(r) for r in mid_rules if r.failures and r.severity != "info"],
        "scan": {"parsed": scan.parsed, "counts": scan.counts(), "by_code": scan.by_code()},
    }
    if gameplay:
        summary["gameplay"] = asdict(gameplay)
        summary["gameplay_stats"] = compare_to_prior(reread, prior, gameplay.tempo_bin)
        parts = [t.part for t in chart.tracks if any(s.kind == "star_power" for s in t.spans)]
        summary["chopt"] = run_chopt(mid, parts, args.chopt)
    lint_into_report(args.dest, summary)  # T19: writes <DEST>.build.json and .md; not part of `ok`
    print(json.dumps(summary, indent=2, default=str))
    ok = all(same.values()) and summary["published_mid"]["error"] == 0
    ok = ok and not any(v.startswith("failed") for v in summary.get("chopt", {}).values())
    return 0 if ok and scan.parsed and not scan.counts().get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
