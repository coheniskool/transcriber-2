"""Read Aaron's filled R12 sheet into `T2_DATA/ratings/`.

Outputs (never a rating that is not in the sheet; a blank cell stays blank):
- `ratings/r12/r12-ratings.csv` : one row per rated play, all five items, trust, familiarity, worst spot,
  notes, plus the song id, the sheet hash and the rubric version. Damaged plays and the repeat are in it;
  tier and the damage kind are NOT (join `private/plays.csv` in R13). Not read by `t2 data gate`.
- `ratings/r12-trust.csv`        : `id, instrument, trust` for the gate (`load_ratings`), real plays only.
  Damaged charts are excluded (their ids belong to the undamaged song). A repeated song whose two plays
  disagree on trust is written as `unsure` (counts as not trusted).
- `ratings/r12/r12-ratings-summary.json`: counts, unrated codes, repeat-consistency (2+ apart on any item).
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from t2 import config
from t2.ratings.sheet import (
    COLUMNS,
    FAMILIARITY_VALUES,
    HEADER_KEY,
    ITEMS,
    RUBRIC_VERSION,
    TRUST_VALUES,
)

FAM_ALIASES = {"know it well": "know it well", "know": "know it well", "well": "know it well",
               "heard it": "heard it", "heard": "heard it", "new": "new"}  # fmt: skip


class IngestError(ValueError):
    """The sheet cannot be ingested; the message lists every problem found."""


def ratings_root() -> Path:
    return config.data_root() / "ratings"


def _read_text(path: Path) -> str:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def read_sheet_rows(path: Path) -> list[dict]:
    """Data rows of the sheet as dicts keyed by `COLUMNS`. Rows before the header row (the `#` lines) and
    fully empty rows are skipped; Excel's trailing commas on a `#` line do not matter."""
    text = _read_text(path)
    rows = list(csv.reader(text.splitlines()))
    start = next((i for i, r in enumerate(rows) if r and r[0].strip().lower() == HEADER_KEY), None)
    if start is None:
        raise IngestError(f"no header row starting with {HEADER_KEY!r} in {path}")
    header = [h.strip().lower() for h in rows[start]]
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        raise IngestError(f"header is missing columns: {', '.join(missing)}")
    out = []
    for r in rows[start + 1 :]:
        if not any(c.strip() for c in r) or r[0].strip().startswith("#"):
            continue
        out.append({h: (r[i].strip() if i < len(r) else "") for i, h in enumerate(header)})
    return out


def _score(raw: str, code: str, item: str, errors: list[str]) -> int | None:
    if raw == "":
        return None
    try:
        f = float(raw)
    except ValueError:
        errors.append(f"{code} {item}: {raw!r} is not a number")
        return None
    if f != int(f) or not 1 <= int(f) <= 5:
        errors.append(f"{code} {item}: {raw!r} must be a whole number 1 to 5")
        return None
    return int(f)


def parse_ratings(sheet_rows: list[dict], plays: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    """(rated rows, unrated codes, errors). `plays` are the private manifest rows (code, id, kind, ...).
    A row with no scores, trust or familiarity is unrated. Any problem is collected, not raised."""
    by_code = {p["code"]: p for p in plays}
    errors: list[str] = []
    seen: set[str] = set()
    rated: list[dict] = []
    unrated: list[str] = []
    for r in sheet_rows:
        code = r.get("code", "").strip().upper()
        if code not in by_code:
            errors.append(f"unknown code {r.get('code')!r}")
            continue
        if code in seen:
            errors.append(f"{code} appears twice")
            continue
        seen.add(code)
        play = by_code[code]
        scores = {it: _score(r.get(it, ""), code, it, errors) for it in ITEMS}
        trust = r.get("trust", "").strip().lower()
        fam_raw = r.get("familiarity", "").strip().lower()
        if trust and trust not in TRUST_VALUES:
            errors.append(f"{code} trust: {r['trust']!r} must be yes, no or unsure")
        fam = FAM_ALIASES.get(fam_raw, "")
        if fam_raw and not fam:
            errors.append(f"{code} familiarity: {r['familiarity']!r} must be one of {FAMILIARITY_VALUES}")
        n_scores = sum(v is not None for v in scores.values())
        if n_scores == 0 and not trust:
            unrated.append(code)
            continue
        if n_scores != len(ITEMS):
            errors.append(f"{code}: {n_scores} of {len(ITEMS)} scores filled in (all five are needed)")
        if not trust:
            errors.append(f"{code}: trust is empty (yes, no or unsure)")
        rated.append(
            {
                "code": code,
                "play_no": int(play["play_no"]),
                "id": play["id"],
                **scores,
                "trust": trust,
                "worst_spot": r.get("worst_spot", ""),
                "familiarity": fam,
                "notes": r.get("notes", ""),
            }
        )
    for code in by_code:
        if code not in seen:
            errors.append(f"{code} is missing from the sheet")
    return rated, unrated, errors


def repeat_consistency(rated: list[dict], plays: list[dict]) -> dict | None:
    """Per-item difference between the two plays of the repeated song, flagged at 2 or more."""
    rep = next((p for p in plays if p["kind"] == "repeat"), None)
    if rep is None:
        return None
    first, second = rep["repeat_of"], rep["code"]
    by = {r["code"]: r for r in rated}
    if first not in by or second not in by:
        return {"first": first, "second": second, "status": "one or both plays unrated"}
    diffs = {it: abs(by[first][it] - by[second][it]) for it in ITEMS}
    return {
        "first": first,
        "second": second,
        "diffs": diffs,
        "flag_2_or_more": [it for it, d in diffs.items() if d >= 2],
        "trust": [by[first]["trust"], by[second]["trust"]],
    }


def trust_rows(rated: list[dict], plays: list[dict]) -> list[dict]:
    """Gate-compatible rows: real plays only; a repeated song with disagreeing trust becomes `unsure`."""
    kind = {p["code"]: p for p in plays}
    verdicts: dict[str, list[str]] = {}
    for r in rated:
        p = kind[r["code"]]
        if p["kind"] in ("real", "repeat"):
            verdicts.setdefault(r["id"], []).append(r["trust"])
    return [
        {"id": sid, "instrument": "drums", "trust": v[0] if len(set(v)) == 1 else "unsure"}
        for sid, v in sorted(verdicts.items())
    ]


def read_plays(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def ingest(
    sheet: Path,
    plays_csv: Path | None = None,
    root: Path | None = None,
    allow_partial: bool = False,
) -> dict:
    """Validate and write. Raises `IngestError` (nothing written) on any problem; with `allow_partial`,
    plays whose row is entirely empty are tolerated and listed as unrated."""
    root = Path(root) if root else ratings_root()
    plays_csv = Path(plays_csv) if plays_csv else root / "r12" / "private" / "plays.csv"
    plays = read_plays(plays_csv)
    sheet_rows = read_sheet_rows(sheet)
    rated, unrated, errors = parse_ratings(sheet_rows, plays)
    if not allow_partial:
        errors += [f"{c} is not rated" for c in unrated]
    if errors:
        raise IngestError("; ".join(errors))
    sheet_sha = hashlib.sha256(Path(sheet).read_bytes()).hexdigest()
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    for r in rated:
        r.update(rubric=RUBRIC_VERSION, sheet_sha256=sheet_sha)
    fields = ["code", "play_no", "id", *ITEMS, "trust", "worst_spot", "familiarity", "notes",
              "rubric", "sheet_sha256"]  # fmt: skip
    out_dir = root / "r12"
    out_dir.mkdir(parents=True, exist_ok=True)
    rated.sort(key=lambda r: r["play_no"])
    _write_csv(out_dir / "r12-ratings.csv", fields, rated)
    trust = trust_rows(rated, plays)
    _write_csv(root / "r12-trust.csv", ["id", "instrument", "trust"], trust)
    summary = {
        "ingested_at": stamp,
        "sheet_sha256": sheet_sha,
        "rubric": RUBRIC_VERSION,
        "n_plays": len(plays),
        "n_rated": len(rated),
        "unrated": unrated,
        "repeat_consistency": repeat_consistency(rated, plays),
        "trust_counts": {v: sum(r["trust"] == v for r in rated) for v in TRUST_VALUES},
    }
    (out_dir / "r12-ratings-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
