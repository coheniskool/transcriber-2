"""`t2 run` override flags and `t2 override` (T15).

    t2 run song.flac --out out --reference-chart "M:\\...\\Song Folder" [--override-parts drums guitar]
                     [--override-mode replace|check] [--tab PART FILE [TRACK]]...
    t2 override apply --analysis out\\analysis.json --part drums --chart <folder> [--mode check] [--out new.json]
    t2 override apply --analysis out\\analysis.json --part guitar --tab song.gp5 --track 0
    t2 override find --artist A --title T [--duration S] [--instrument drums]   (Chorus Encore search; no download)

`override apply` re-aligns against the stems already in the song folder (CPU only, no GPU lock needed).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from t2.emit import emit
from t2.overrides.apply import OverrideReport, OverrideSpec
from t2.overrides.follow.settings import FollowSettings

PARTS = ["drums", "guitar", "bass", "rhythm", "keys"]


def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--reference-chart", type=Path, default=None, help="CH song folder to use as a reference"
    )
    p.add_argument("--override-parts", nargs="+", default=["drums"], choices=PARTS, metavar="PART")
    p.add_argument(
        "--tab",
        nargs="+",
        action="append",
        default=[],
        metavar="PART_FILE_TRACK",
        help="PART FILE [TRACK]: a Guitar Pro (.gp3-.gp5) or MIDI file for one part; repeatable",
    )
    p.add_argument(
        "--track",
        action="append",
        default=[],
        metavar="PART=INDEX|NAME",
        help="which track of a --tab file feeds PART when the file has several candidates; repeatable. "
        "PART=auto-follow lets the audio choose between tied tracks (best follow kappa, by >= 0.10)",
    )
    p.add_argument("--override-mode", choices=["replace", "check"], default="replace")
    add_follow_args(p)


def add_follow_args(p: argparse.ArgumentParser) -> None:
    """Merge settings of the tempo-following tab aligner (R18b)."""
    p.add_argument(
        "--follow-audio-only",
        choices=["drop", "keep"],
        default="drop",
        help="detector events the tab does not have, inside sections the tab covers: drop (default) "
        "or keep them (they are flagged either way)",
    )
    p.add_argument(
        "--follow-tab-only",
        choices=["drop", "emit_flagged"],
        default="drop",
        help="tab events with no onset in the recording: drop (default) or emit at the predicted "
        "time with confidence 0",
    )


def follow_settings(args: argparse.Namespace) -> FollowSettings | None:
    """FollowSettings from the CLI flags; None when they are all at their defaults."""
    ao = getattr(args, "follow_audio_only", "drop")
    to = getattr(args, "follow_tab_only", "drop")
    if ao == "drop" and to == "drop":
        return None
    return FollowSettings(audio_only=ao, tab_only=to)


def specs_from_run_args(args: argparse.Namespace) -> list[OverrideSpec]:
    specs: list[OverrideSpec] = []
    chosen = _parse_tracks(getattr(args, "track", None) or [])
    if args.reference_chart:
        for part in args.override_parts:
            specs.append(OverrideSpec(part, "chart", args.reference_chart, args.override_mode))
    for item in args.tab:
        if len(item) not in (2, 3) or item[0] not in PARTS:
            raise SystemExit(f"--tab wants PART FILE [TRACK] with PART in {PARTS}, got {item}")
        track: int | str | None = None
        if len(item) == 3:
            track = int(item[2]) if item[2].isdigit() else item[2]
        if track is None:
            track = chosen.get(item[0])
        specs.append(
            OverrideSpec(
                item[0],
                "tab",
                Path(item[1]),
                args.override_mode,
                track,
                follow=follow_settings(args),
            )
        )
    unused = set(chosen) - {s.part for s in specs if s.kind == "tab"}
    if unused:
        raise SystemExit(f"--track given for {sorted(unused)} but no --tab for that part")
    return specs


def _parse_tracks(items: list[str]) -> dict[str, int | str]:
    out: dict[str, int | str] = {}
    for it in items:
        part, eq, val = it.partition("=")
        if not eq or part not in PARTS or not val:
            raise SystemExit(f"--track wants PART=INDEX|NAME with PART in {PARTS}, got {it!r}")
        out[part] = int(val) if val.isdigit() else val
    return out


def report_line(r: OverrideReport) -> dict:
    a = r.align
    if (
        r.source == "override.follow"
    ):  # the tempo-following aligner: content measures, no ms criterion
        return {
            "part": r.part,
            "mode": r.mode,
            "applied": r.applied,
            "source": r.source,
            "reason": r.reason,
            "audio": r.audio,
            "kappa": a.get("kappa"),
            "song_kappa": a.get("song_kappa"),
            "null": a.get("null"),  # k, null mean / p95, z-score and excess over p95 (R18b-null)
            "null_z": (a.get("null") or {}).get("z"),
            "song_null_z": (a.get("song_null") or {}).get("z"),
            "placement": a.get("placement"),
            "agreement": a.get("agreement"),
            "sequence_agreement": a.get("sequence_agreement"),
            "rhythm_ratio": a.get("rhythm_ratio"),
            "section_coverage": a.get("section_coverage"),
            "uncovered_sections": a.get("uncovered_sections"),
            "audio_only_spans": a.get("audio_only_spans"),
            "transposition": a.get("transposition"),
            "f1_vs_reference": r.f1,
        }
    return {
        "part": r.part,
        "mode": r.mode,
        "applied": r.applied,
        "source": r.source,
        "reason": r.reason,
        "audio": r.audio,
        "offset_s": a.get("offset_s"),
        "residual_median_s": a.get("residual_median_s"),
        "window_spread_s": a.get("window_spread_s"),
        "aligned_within_20ms": r.aligned_within_20ms,
        "f1_vs_reference": r.f1,
        "f1_searched": r.f1_searched,
    }


def _apply(args: argparse.Namespace) -> int:
    from t2.overrides.apply import apply_overrides
    from t2.pipeline import engine_version, write_analysis
    from t2.schema import io

    af = io.load(args.analysis)
    if bool(args.chart) == bool(args.tab):
        raise SystemExit("give exactly one of --chart or --tab")
    track = args.track
    if isinstance(track, str) and track.isdigit():
        track = int(track)
    spec = OverrideSpec(
        args.part,
        "chart" if args.chart else "tab",
        args.chart or args.tab,
        args.mode,
        track,
        max_lag_s=args.max_lag_ms / 1000.0,
        follow=follow_settings(args) if args.tab else None,
    )
    reps = apply_overrides(af, args.analysis.parent, [spec], version=engine_version())
    for r in reps:
        emit(type="info", check="override", **report_line(r))
    if args.report:
        args.report.write_text(
            json.dumps([{**report_line(r), "align": r.align} for r in reps], indent=2),
            encoding="utf-8",
        )
    if args.dry_run:
        return 0
    write_analysis(af, args.out or args.analysis)
    emit(type="done", command="override apply", analysis=str(args.out or args.analysis))
    return 0 if all(r.applied for r in reps) else 1


def _find(args: argparse.Namespace) -> int:
    from t2.overrides.chorus import search

    res = search(args.artist, args.title, duration_s=args.duration, instrument=args.instrument)
    emit(type="info", check="chorus", status=res.status, detail=res.detail)
    for c in res.candidates[:10]:
        emit(
            type="info",
            check="chorus_candidate",
            md5=c.md5,
            name=c.name,
            artist=c.artist,
            charter=c.charter,
            length_s=c.length_s,
            score=c.score,
            reasons=list(c.reasons),
            download_url=c.download_url,
        )
    emit(type="done", command="override find")
    return 0 if res.status == "found" else 1


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("override", help="tab, MIDI and reference-chart overrides")
    s = p.add_subparsers(dest="override_command", required=True)
    a = s.add_parser("apply", help="override one part of an existing analysis.json")
    a.add_argument("--analysis", type=Path, required=True)
    a.add_argument("--part", choices=PARTS, required=True)
    a.add_argument("--chart", type=Path, default=None, help="CH song folder or notes.mid/.chart")
    a.add_argument("--tab", type=Path, default=None, help=".gp3-.gp5 or MIDI file")
    a.add_argument(
        "--track",
        default=None,
        help="tab track index or name; required when several tracks could fit "
        "(auto-follow: let the audio choose between tied tracks)",
    )
    a.add_argument("--mode", choices=["replace", "check"], default="replace")
    a.add_argument("--max-lag-ms", type=float, default=1500.0)
    add_follow_args(a)
    a.add_argument("--out", type=Path, default=None, help="default: overwrite --analysis")
    a.add_argument("--report", type=Path, default=None, help="write the alignment report as JSON")
    a.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    a.set_defaults(func=_apply)
    f = s.add_parser("find", help="search Chorus Encore for a chart (no download)")
    f.add_argument("--artist", required=True)
    f.add_argument("--title", required=True)
    f.add_argument("--duration", type=float, default=None)
    f.add_argument("--instrument", default=None)
    f.set_defaults(func=_find)
