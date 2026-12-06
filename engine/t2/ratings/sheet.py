"""The R12 rating sheet: text, columns and writer.

The rubric is `rubric-v1` (SPEC-chart-gate.md section 4) with one change, made on the boss ruling of
2026-12-05: Aaron plays a regular 4-lane kit (four pads, kick pedal, no cymbal pads), so the
Lane / kit mapping row no longer asks him to judge cymbals against toms. The other four rows are verbatim.
A reworded anchor is a new rubric version, so the sheet and every ingested rating say `rubric-v1-4pad`;
ratings under this version are not pooled with a plain `rubric-v1` rating (e.g. the AC14 playtest) until
the boss says so.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

RUBRIC_VERSION = "rubric-v1-4pad"
SHEET_NAME = "R12-rating-sheet.csv"
HOWTO_NAME = "R12-how-to-rate.md"

ITEMS = ("sync", "completeness", "kit_mapping", "pattern_feel", "playability")
TRUST_VALUES = ("yes", "no", "unsure")
FAMILIARITY_VALUES = ("know it well", "heard it", "new")
COLUMNS = (
    "play_no", "code", "artist", "title",
    *ITEMS,
    "trust", "worst_spot", "familiarity", "notes",
)  # fmt: skip
HEADER_KEY = "play_no"

RUBRIC_ROWS = (
    ("Sync (notes land on the hits)", "on the hits everywhere", "one or two short spots off",
     "noticeably early or late in places, or a constant offset that needed calibrating",
     "drifts, or off for whole sections", "cannot be played to the audio"),
    ("Completeness (what the drums play is charted; consistent simplification is fine)", "nothing missing",
     "a fill or a few bars missing", "a section missing or clearly too sparse", "several sections missing",
     "most of the song missing"),
    (("Kit mapping, 4 pads + kick (kick and snare where you expect them; the other three pads used in a "
     "sensible order for what is playing. Do NOT judge cymbal versus tom)"), "as expected throughout",
     "a few odd choices", "recurring wrong choices you notice", "often wrong", "makes no sense"),
    ("Pattern feel (the same musical idea is charted the same way each time)", "consistent",
     "minor variation", "noticeable inconsistency", "frequent inconsistency", "random"),
    ("Playability (feels like playing the drums; physically sensible)", "feels like the instrument",
     "a few awkward spots", "some awkward or impossible bits", "often awkward", "cannot be played as drums"),
)  # fmt: skip


def instruction_lines(n_plays: int, songs_dir: str) -> list[str]:
    """The text that heads the sheet. Same wording in the CSV (as `#` rows) and in the how-to file."""
    return [
        f"R12 drum chart rating sheet ({RUBRIC_VERSION}). {n_plays} plays, about 2 hours, as many sittings as you like.",
        "DAYTIME ONLY: please play these in the daytime, out of respect for your neighbours. There is no other time limit.",
        f"SETUP: point Clone Hero at {songs_dir} and rescan. Songs show as 'R01 - Title' to 'R{n_plays:02d} - Title'.",
        ("HOW TO PLAY: Drums, Expert, your regular 4-lane kit (four pads and the kick pedal, no cymbal pads), 2x kick OFF. "
        "Play each song once, in order R01 first, and rate it straight after."),
        ("BLIND: do not look up who charted a song, and do not open the chart folders. Some charts are deliberately damaged "
        "and one song appears twice; you are not told which. Rate every play as if it were new, without checking earlier ratings."),
        ("FIVE-LANE CHARTS: a few charts may show a fifth lane (orange). Play what you can on your four pads; if the lane layout "
        "made a chart unplayable on your kit, write 'kit' in Notes and rate honestly."),
        "SCALE: score the five items 1 to 5 as whole numbers (no halves). 5 is best. Anchors:",
        *[
            f"  {name}: 5 = {a5}; 4 = {a4}; 3 = {a3}; 2 = {a2}; 1 = {a1}"
            for name, a5, a4, a3, a2, a1 in RUBRIC_ROWS
        ],
        "TRUST: would you accept this chart as the answer key for the drums on this song? Type yes, no or unsure.",
        "WORST SPOT (optional): the time as mm:ss and a few words, e.g. '2:10 fill is missing'.",
        "FAMILIARITY: type 'know it well', 'heard it' or 'new'. It is only used to split results, never to drop a rating.",
        ("REPLY FORMAT: fill in the blank cells below (one row per play), save the file as CSV with the same name, and tell "
        "Claude where you saved it. Leave a cell empty rather than guess; a row with some but not all five scores is rejected. "
        "Do not change play_no, code, artist or title. Do not edit or delete the lines starting with #."),
    ]


def write_sheet(path: Path, rows: Sequence[dict], songs_dir: str) -> None:
    """`rows`: dicts with play_no, code, artist, title. Scores and answers are written empty. UTF-8 with BOM
    so Excel reads accents; instruction lines are single quoted cells starting with `#`."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        for line in instruction_lines(len(rows), songs_dir):
            w.writerow(["# " + line])
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r.get(c, "") for c in COLUMNS])


def write_howto(path: Path, n_plays: int, songs_dir: str) -> None:
    lines = instruction_lines(n_plays, songs_dir)
    body = "# R12: how to rate\n\n" + "\n\n".join(lines) + "\n\nThe sheet to fill in is `" + SHEET_NAME + "`.\n"
    Path(path).write_text(body, encoding="utf-8")
