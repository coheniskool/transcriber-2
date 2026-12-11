"""`t2 bench eval-v2`: score cached `analysis.json` outputs against their charts (R5).

Nothing here runs a detector: predictions are read from the `analysis.json` each pair already has, so a cached
run (T11's, say) re-scores for free. The independent offsets come from the chart and the audio only (never the
analysis) and are cached in `offsets.jsonl`.

Pairs file: `[{id, chart, analysis, mix?, slug?, tier?, leakage_tag?, artist_in_strum_train?, in_envelope?,
parts?, offset_record?}]` (T11's `f1_pairs.json` has `id`, `chart`, `mix`, `analysis`).

`parts` limits which instruments are scored (a locked set is per instrument); the offset still uses the whole chart.
`offset_record` is a registered `OffsetRecord` dict (real-release arm, R4 section 1 first signal): it is used as is,
and the prediction is moved into the chart clock by it before scoring, so the +-200 ms searched offset and STRUM's
own search work on a recording that starts seconds away from the chart audio.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from t2.bench import eval_report as rep
from t2.bench import eval_stats as st
from t2.bench.canon import CanonTrack, canonicalise
from t2.bench.eval_v2 import score_part, strum_method
from t2.bench.offsets import (
    OffsetCache,
    OffsetRecord,
    cache_key,
    estimate_independent,
    sha256_file,
    summed_arm_signals,
)
from t2.overrides.chart_ref import SUPPORTED, _chart_file, read_beat_fn, read_chart_part
from t2.schema.events import Track

PARTS = ("drums", "guitar", "bass")


def load_pred_track(analysis: Path, part: str) -> Track | None:
    """The detector output for `part` as a `Track` (audio seconds), or None when that detector did not finish."""
    from t2.schema.io import load

    det = load(analysis).parts.get(part)
    if det is None or det.value is None:
        return None
    v = det.value
    if isinstance(v, Track):
        return v
    return Track(
        part=part,  # type: ignore[arg-type]
        notes=list(getattr(v, "notes", []) or []),
        hits=list(getattr(v, "hits", []) or []),
        lyrics=list(getattr(v, "lyrics", []) or []),
        spans=list(getattr(v, "spans", []) or []),
    )


def shift_clock(track: CanonTrack, a: float) -> CanonTrack:
    """`track` (audio seconds) with `a` taken off every time, notes and gems alike."""
    return replace(
        track,
        gems=[
            replace(g, time=g.time - a, end=None if g.end is None else g.end - a)
            for g in track.gems
        ],
        notes=[replace(n, onset=n.onset - a, offset=n.offset - a) for n in track.notes],
    )


def song_offset(
    chart_dir: Path,
    refs: dict[str, CanonTrack],
    mix: Path | None,
    cache: OffsetCache | None,
    arm: str = "summed",
) -> OffsetRecord:
    """One independent offset per (song, arm), from the chart and audio only; cached by chart and audio hashes."""
    drum = refs.get("drums")
    others = {p: [g.time for g in t.gems] for p, t in refs.items() if p != "drums"}
    sigs = summed_arm_signals(chart_dir, [g.time for g in drum.gems] if drum else [], others, mix)
    chart_sha = sha256_file(_chart_file(chart_dir))
    key = cache_key(chart_sha, [sha256_file(p) for s in sigs for p in s.audio], arm)
    if cache is not None and (hit := cache.get(key)) is not None:
        return hit
    rec = estimate_independent(sigs, record_alternates=True)
    if cache is not None:
        cache.put(key, rec)
    return rec


def score_pair(
    pair: dict,
    *,
    arm: str = "summed",
    parts: Sequence[str] = PARTS,
    cache: OffsetCache | None = None,
    use_strum: bool = True,
) -> list[dict]:
    """Rows (one per part) for one song. No detector is run."""
    chart_dir = Path(pair["chart"])
    refs: dict[str, CanonTrack] = {}
    for p in PARTS if pair.get("parts") else parts:
        if p in SUPPORTED:
            try:
                refs[p] = canonicalise(read_chart_part(chart_dir, p, raw_sustains=True).track)  # type: ignore[arg-type]
            except (FileNotFoundError, ValueError):
                continue
    mix = Path(pair["mix"]) if pair.get("mix") else None
    registered = pair.get("offset_record")
    if registered is None and arm == "release":
        raise ValueError(f"{pair['id']}: the release arm needs a registered offset_record")
    rec = (
        OffsetRecord(**registered) if registered else song_offset(chart_dir, refs, mix, cache, arm)
    )
    clock = rec.a if registered and rec.a is not None else 0.0
    beat_of = read_beat_fn(chart_dir)
    rows = []
    for p, ref in refs.items():
        if p not in (pair.get("parts") or parts):
            continue
        pred_track = load_pred_track(Path(pair["analysis"]), p)
        pred = (
            canonicalise(pred_track, side="prediction") if pred_track else CanonTrack(p, ref.kind)
        )
        if clock:
            pred = shift_clock(pred, clock)
        score = score_part(ref, pred, None if rec.a is None else rec.a - clock, beat_of=beat_of)
        if clock:
            score["offset_s"] = rec.a
        rows.append(
            {
                "song": pair["id"],
                "instrument": p,
                "arm": arm,
                "tier": pair.get("tier"),
                "leakage_tag": pair.get("leakage_tag", "unknown"),
                "artist_in_strum_train": pair.get("artist_in_strum_train"),
                "in_envelope": pair.get("in_envelope", True),
                "offset": {**rec.to_dict(), "clock_s": clock},
                "score": score,
                "strum": strum_method(ref, pred) if use_strum and score.get("scored") else None,
                "n_dropped": {"ref": ref.dropped, "pred": pred.dropped},
                "analysis": str(pair["analysis"]),
                "analysis_sha256": sha256_file(Path(pair["analysis"])),
            }
        )
    return rows


def run_cli(args: argparse.Namespace) -> int:
    pairs = json.loads(Path(args.pairs).read_text(encoding="utf-8"))
    out = Path(args.out)
    cache = (
        OffsetCache(Path(args.offsets_cache))
        if args.offsets_cache
        else OffsetCache(out / "offsets.jsonl")
    )
    rows: list[dict] = []
    for p in pairs:
        rows += score_pair(p, arm=args.arm, cache=cache)
    mix_checks = []
    if args.check_mix_clock:
        from t2.bench.offsets import stems_of
        from t2.bench.summed_mix import check_mix_clock

        for p in pairs:
            if p.get("mix"):
                stems = [
                    s
                    for s in Path(p["chart"]).iterdir()
                    if s.suffix.lower() in (".ogg", ".opus", ".mp3", ".wav", ".flac")
                ]
                mix_checks.append(
                    check_mix_clock(Path(p["mix"]), stems or stems_of(Path(p["chart"]), ""))
                )
    controls = rep.run_controls(
        mix_checks, None if args.skip_mutation_suite else rep.run_mutation_suite()
    )
    prov = rep.provenance(
        set_name=args.set,
        manifest_sha256=args.manifest_sha256,
        arms=[args.arm],
        cache={"analysis": "read from cache", "offsets": str(cache.path)},
    )
    locked = None
    if args.set == "locked":
        if not args.locked_log:
            print("a locked run needs --locked-log", file=sys.stderr)
            return 2
        log = rep.LockedRunLog(Path(args.locked_log))
        locked = log.start(
            {
                "run_id": args.run_id,
                "purpose": args.purpose,
                "decision_rule": args.decision_rule,
                "written_before_run": True,
                "milestone": args.milestone,
                "benchmark": args.benchmark,
                "manifest_sha256": args.manifest_sha256,
                "rerun_of": args.rerun_of,
                "rerun_reason": args.rerun_reason,
                "t2_commit": prov["t2_commit"],
                "dirty": prov["dirty"],
            }
        )
    baseline = st.load_baseline(Path(args.baseline)) if args.baseline else None
    report = rep.build_report(rows, prov, controls, baseline=baseline, locked_run=locked)
    paths = rep.write_report(report, out)
    if args.accept_baseline:
        if not (args.who and args.reason):
            print("--accept-baseline needs --who and --reason", file=sys.stderr)
            return 2
        st.accept_baseline(
            Path(args.baseline or out / "baseline.json"),
            rep.baseline_scores(rows),
            protocol=rep.PROTOCOL,
            commit=str(prov["t2_commit"]),
            provenance=prov,
            who=args.who,
            reason=args.reason,
        )
    print(
        f"report: {paths['md']}  valid={report['T0']['valid']}  bench_fails={report['T0']['bench_fails']}"
    )
    return 0 if report["T0"]["valid"] and not report["T0"]["bench_fails"] else 1


def register(sub: argparse._SubParsersAction) -> None:
    """Add `t2 bench eval-v2`."""
    bench = sub.choices.get("bench") or sub.add_parser("bench", help="benchmarks")
    bs = getattr(bench, "_t2_sub", None)
    if bs is None:
        bs = bench.add_subparsers(dest="bench_command", required=True)
        bench._t2_sub = bs
    p = bs.add_parser("eval-v2", help="eval-v2 report from cached analysis.json files")
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--set", choices=["dev", "locked"], default="dev")
    p.add_argument("--arm", choices=["summed", "release"], default="summed")
    p.add_argument("--manifest-sha256", default=None)
    p.add_argument("--offsets-cache", type=Path, default=None)
    p.add_argument("--baseline", type=Path, default=None)
    p.add_argument("--accept-baseline", action="store_true")
    p.add_argument("--who", default=None)
    p.add_argument("--reason", default=None)
    p.add_argument("--skip-mutation-suite", action="store_true")
    p.add_argument("--check-mix-clock", action="store_true")
    p.add_argument("--locked-log", type=Path, default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--purpose", default=None)
    p.add_argument("--decision-rule", default=None)
    p.add_argument("--milestone", default=None)
    p.add_argument("--benchmark", default="charts")
    p.add_argument("--rerun-of", default=None)
    p.add_argument("--rerun-reason", default=None)
    p.set_defaults(func=run_cli)
