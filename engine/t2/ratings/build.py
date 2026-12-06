"""Build the R12 rating folder, sheet and private manifests (CPU only, no GPU).

Layout under `T2_DATA/ratings/`:

    r12/for-aaron/Songs/R01..R20/   chart + audio + scrubbed song.ini (what Aaron plays)
    r12/for-aaron/R12-rating-sheet.csv, R12-how-to-rate.md
    r12/private/order-manifest.json   code order, written before anything is selected
    r12/private/selection.json        the selection and its hashes
    r12/private/plays.csv             code -> song, kind, tier, damage, half (NOT shown to Aaron)
    r12/private/build.json            seed, hashes, leak check, damage verification
    r12-split.csv                     halves A/B (SPEC section 6.4)

Never committed: charts and audio live on F:. The song names are visible on purpose (SPEC section 4);
charter, icon, source, album, genre, year, links and the original folder name are removed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from t2 import config
from t2.data.chartio import AUDIO_EXT, parse_song_ini, read_text, strip_tags
from t2.ratings import damage, plan, sheet

DEFAULT_KEPT = Path(__file__).resolve().parents[1] / "data" / "r12_kept_ids.tsv"
# song.ini keys removed from the copies (identify the charter, source, tier or release)
DROP_INI_KEYS = {
    "charter", "frets", "icon", "album", "genre", "year", "playlist", "sub_playlist", "loading_phrase",
    "tags", "unlock_id", "album_track", "playlist_track", "source", "video", "video_start_time",
    "video_end_time", "video_loop", "background", "modchart", "cassettecolor",
}  # fmt: skip
DROP_INI_PREFIXES = ("banner_link", "link_name", "link_", "icon", "charter")
DROP_CHART_KEYS = {"charter", "album", "year", "genre", "mediatype", "musicstream_"}  # .chart [Song]


class BuildError(Exception):
    """A precondition of the build failed (missing song, leak, damage that does not verify)."""


# ── Kept set ───────────────────────────────────────────────────────────────────


def load_kept(path: Path = DEFAULT_KEPT) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def resolve_kept(kept: list[dict], index) -> dict[str, dict]:
    """id -> index row (dict) for every kept id; raises when one is missing or unusable."""
    by_id = {r["id"]: r for r in index.to_dict("records")}
    out: dict[str, dict] = {}
    for k in kept:
        row = by_id.get(k["id"])
        if row is None:
            raise BuildError(f"kept song not in the index: {k['id']}")
        if "X" not in str(row.get("diffs_drums") or "") or not Path(row["path"]).is_dir():
            raise BuildError(f"no Expert drums or no folder: {k['id']}")
        out[k["id"]] = {**row, "group": k["group"], "r9_code": k["r9_code"]}
    return out


# ── Scrubbing ──────────────────────────────────────────────────────────────────


def scrub_ini(text: str, code: str, title: str) -> str:
    """The song.ini with identifying keys removed and `name` set to `Rxx - title`."""
    out: list[str] = []
    has_name = False
    for line in text.splitlines():
        s = line.strip()
        if "=" in s and not s.startswith(("[", ";", "#")):
            key = s.split("=", 1)[0].strip().lower()
            if key in DROP_INI_KEYS or key.startswith(DROP_INI_PREFIXES):
                continue
            if key == "name":
                out.append(f"name = {code} - {title}")
                has_name = True
                continue
            if key == "artist":
                out.append(f"artist = {strip_tags(s.split('=', 1)[1]).strip()}")
                continue
        out.append(line)
    if not has_name:
        out.insert(1 if out and out[0].strip().startswith("[") else 0, f"name = {code} - {title}")
    return "\n".join(out) + "\n"


def scrub_chart(text: str) -> str:
    """A `.chart` with the [Song] metadata lines that name the charter, release or source removed."""
    out, in_song = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("["):
            in_song = s.lower() == "[song]"
        elif in_song and "=" in s:
            key = s.split("=", 1)[0].strip().lower()
            if key in DROP_CHART_KEYS:
                continue
        out.append(line)
    return "\n".join(out) + "\n"


def clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", strip_tags(s or "")).strip()


def _tokens(row: dict, ini: dict) -> list[str]:
    """Strings that must not survive in a copy: charter, icon, and the original folder name's slug."""
    toks = {clean_text(ini.get("charter", "")), clean_text(ini.get("frets", "")), str(ini.get("icon", "")).strip(),
            clean_text(str(row.get("charter") or "")), str(row.get("icon") or "").strip()}  # fmt: skip
    return sorted(t.lower() for t in toks if len(t) >= 4 and not t.isdigit())


def leak_check(folder: Path, tokens: list[str]) -> list[str]:
    """Tokens found (case-insensitive) in the folder's song.ini or chart file."""
    hits = []
    for name in ("song.ini", "notes.mid", "notes.chart"):
        p = Path(folder) / name
        if not p.is_file():
            continue
        blob = p.read_bytes().lower()
        hits += [f"{name}: {t!r}" for t in tokens if t.encode("utf-8", "ignore") in blob]
    return hits


# ── One folder ─────────────────────────────────────────────────────────────────


def build_folder(
    row: dict, dst: Path, code: str, damaged_notes: Path | None = None
) -> dict:
    """Copy one chart folder to `dst` (chart, audio, scrubbed ini). `damaged_notes` replaces notes.mid.
    Returns facts about the copy for the private manifest."""
    src = Path(row["path"])
    ini = parse_song_ini(src / "song.ini")
    title = clean_text(ini.get("name") or row.get("title") or "")
    artist = clean_text(ini.get("artist") or row.get("artist") or "")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    chart = next((n for n in ("notes.mid", "notes.chart") if (src / n).is_file()), None)
    if chart is None:
        raise BuildError(f"no chart file in {src}")
    if damaged_notes is not None:
        shutil.copy2(damaged_notes, dst / "notes.mid")
    elif chart == "notes.chart":
        (dst / chart).write_text(scrub_chart(read_text(src / chart)), encoding="utf-8")
    else:
        shutil.copy2(src / chart, dst / chart)
    ini_text = read_text(src / "song.ini") if (src / "song.ini").is_file() else "[Song]\n"
    (dst / "song.ini").write_text(scrub_ini(ini_text, code, title), encoding="utf-8")
    n_audio = 0
    for f in sorted(src.iterdir()):
        if f.is_file() and f.suffix.lower() in AUDIO_EXT:
            shutil.copy2(f, dst / f.name)
            n_audio += 1
    return {
        "artist": artist,
        "title": title,
        "chart_file": chart,
        "n_audio": n_audio,
        "notes_sha256": hashlib.sha256((dst / chart).read_bytes()).hexdigest(),
        "five_lane": str(ini.get("five_lane_drums", "")).lower() in ("true", "1"),
        "pro_drums": str(ini.get("pro_drums", "")).lower() in ("true", "1"),
        "leaks": leak_check(dst, _tokens(row, ini)),
    }


# ── The build ──────────────────────────────────────────────────────────────────

PLAY_FIELDS = ["play_no", "code", "kind", "id", "damage", "repeat_of", "tier", "half", "group", "r9_code",
               "familiarity_chosen", "chart_file", "five_lane", "pro_drums", "artist", "title",
               "notes_sha256"]  # fmt: skip


def _file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(
    index,
    kept_path: Path = DEFAULT_KEPT,
    root: Path | None = None,
    seed: int = plan.SEED,
    dry_run: bool = False,
    log=print,
) -> dict:
    """Run the whole R12 build. `index` is the ch-index DataFrame (with `tier`)."""
    root = Path(root) if root else config.data_root() / "ratings"
    r12 = root / "r12"
    priv = r12 / "private"
    aaron = r12 / "for-aaron"
    songs = aaron / "Songs"

    kept = load_kept(kept_path)
    rows = resolve_kept(kept, index)

    # 1. fix the code order from ids alone, and write it before any tier is read
    order = plan.fix_order(list(rows), seed)
    om = plan.order_manifest(order, seed)
    om_path = priv / "order-manifest.json"
    if om_path.is_file():
        old = json.loads(om_path.read_text(encoding="utf-8"))
        if old.get("sha256") != om["sha256"]:
            raise BuildError(f"{om_path} exists with a different order; refusing to change a fixed order")
    elif not dry_run:
        priv.mkdir(parents=True, exist_ok=True)
        om_path.write_text(json.dumps(om, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"order manifest sha256 {om['sha256']}")

    # 2. select (the only step that reads tiers), 3. play order, 4. halves
    tiers = {i: int(r["tier"]) for i, r in rows.items()}
    sel = plan.select(om, tiers, seed)
    plays = plan.play_order(sel, seed)
    half = plan.split_halves(plays, tiers, seed)
    for w in sel.warnings:
        log("WARNING: " + w)

    familiar = {i for i, r in rows.items() if r["group"] == "familiar"}
    rated_familiar = sum(1 for p in plays if p.kind == "real" and p.id in familiar)
    summary = {
        "seed": seed,
        "order_sha256": om["sha256"],
        "selection": sel.as_dict(),
        "selection_sha256": plan.sha256_json(sel.as_dict()),
        "n_plays": len(plays),
        "rated_familiarity_chosen": rated_familiar,
        "damaged_familiarity_chosen": sum(1 for i, _k in sel.damaged if i in familiar),
        "warnings": sel.warnings,
    }
    if dry_run:
        return {**summary, "plays": [p.__dict__ for p in plays]}

    # damaged charts first (needs audio decoding for the deleted section)
    work = priv / "damaged"
    work.mkdir(parents=True, exist_ok=True)
    damaged_files: dict[str, Path] = {}
    damage_report: dict[str, dict] = {}
    for p in plays:
        if p.kind != "damaged":
            continue
        row = rows[p.id]
        sig = None
        if p.damage == "delete_15pct":
            from t2.gate.audiosig import load_signal

            sig = load_signal(Path(row["path"]), "drums")
        out = work / f"{p.code}.notes.mid"
        mutated, details = damage.make_damaged(Path(row["path"]), out, p.damage, sig)
        probe = work / f"{p.code}-probe"
        probe.mkdir(exist_ok=True)
        shutil.copy2(out, probe / "notes.mid")
        problems = damage.verify(mutated, probe)
        shutil.rmtree(probe)
        if problems:
            raise BuildError(f"{p.code} ({p.damage}) does not read back as mutated: {problems}")
        damaged_files[p.code] = out
        damage_report[p.code] = {"kind": p.damage, **details, "verified": True}
        log(f"{p.code}: {p.damage} written and verified {details}")

    # folders
    songs.mkdir(parents=True, exist_ok=True)
    facts: dict[str, dict] = {}
    leaks: dict[str, list[str]] = {}
    for p in plays:
        f = build_folder(rows[p.id], songs / p.code, p.code, damaged_files.get(p.code))
        facts[p.code] = f
        if f["leaks"]:
            leaks[p.code] = f["leaks"]
    if leaks:
        raise BuildError(f"blindness leak: {leaks}")

    # manifests
    play_rows = []
    for p in plays:
        r = rows[p.id]
        f = facts[p.code]
        play_rows.append(
            {
                "play_no": p.n, "code": p.code, "kind": p.kind, "id": p.id, "damage": p.damage,
                "repeat_of": p.repeat_of, "tier": r["tier"], "half": half[p.code], "group": r["group"],
                "r9_code": r["r9_code"], "familiarity_chosen": int(p.id in familiar),
                "chart_file": f["chart_file"], "five_lane": int(f["five_lane"]),
                "pro_drums": int(f["pro_drums"]), "artist": f["artist"], "title": f["title"],
                "notes_sha256": f["notes_sha256"],
            }
        )  # fmt: skip
    with (priv / "plays.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PLAY_FIELDS)
        w.writeheader()
        w.writerows(play_rows)
    split_path = root / "r12-split.csv"
    with split_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "half", "kind", "tier"])
        for pr in play_rows:
            w.writerow([pr["code"], pr["half"], pr["kind"], pr["tier"]])
    (priv / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    sheet_path = aaron / sheet.SHEET_NAME
    sheet.write_sheet(
        sheet_path,
        [{"play_no": p["play_no"], "code": p["code"], "artist": p["artist"], "title": p["title"]} for p in play_rows],
        str(songs),
    )
    sheet.write_howto(aaron / sheet.HOWTO_NAME, len(play_rows), str(songs))
    build_info = {
        **summary,
        "damage": damage_report,
        "plays_sha256": plan.sha256_json(play_rows),
        "split_sha256": _file_sha(split_path),
        "sheet_sha256": _file_sha(sheet_path),
        "rubric": sheet.RUBRIC_VERSION,
        "paths": {"folder": str(songs), "sheet": str(sheet_path), "private": str(priv)},
        "leak_check": "clean",
        "five_lane_plays": sum(1 for pr in play_rows if pr["five_lane"]),
    }
    (priv / "build.json").write_text(json.dumps(build_info, indent=2), encoding="utf-8")
    return build_info


# ── CLI ────────────────────────────────────────────────────────────────────────


def _build_cli(args: argparse.Namespace) -> int:
    import pandas as pd

    index = pd.read_parquet(config.datasets_dir() / "ch-index.parquet")
    try:
        info = build(index, Path(args.kept), Path(args.out) if args.out else None, args.seed, args.dry_run)
    except (BuildError, plan.PlanError) as e:
        print(f"R12 build failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in info.items() if k != "plays"}, indent=2))
    return 0


def _ingest_cli(args: argparse.Namespace) -> int:
    from t2.ratings import ingest

    try:
        s = ingest.ingest(Path(args.sheet), allow_partial=args.allow_partial,
                          root=Path(args.out) if args.out else None)  # fmt: skip
    except ingest.IngestError as e:
        print(f"R12 ingest failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(s, indent=2))
    return 0


def register(sub) -> None:
    p = sub.add_parser("ratings", help="R12 blind drum-chart rating folder, sheet and ingest")
    rs = p.add_subparsers(dest="ratings_command", required=True)
    b = rs.add_parser("build", help="build the rating folder and sheet (CPU only)")
    b.add_argument("--kept", default=str(DEFAULT_KEPT), help="TSV of kept ids")
    b.add_argument("--out", help="ratings root (default T2_DATA/ratings)")
    b.add_argument("--seed", type=int, default=plan.SEED)
    b.add_argument("--dry-run", action="store_true", help="print the selection, write nothing")
    b.set_defaults(func=_build_cli)
    i = rs.add_parser("ingest", help="read Aaron's filled sheet into T2_DATA/ratings")
    i.add_argument("sheet", help="the filled CSV")
    i.add_argument("--out", help="ratings root (default T2_DATA/ratings)")
    i.add_argument("--allow-partial", action="store_true", help="tolerate plays with an empty row")
    i.set_defaults(func=_ingest_cli)
