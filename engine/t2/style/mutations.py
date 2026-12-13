"""S6b: the mutation spec (AC-S4): one deliberately broken chart per lint rule, as data S6c executes.

`mutations.yaml` (next to this file) holds three lists, all rendered by `materialise` into a song folder
(`notes.chart`, or `notes.mid` for vocals) that `t2.style.features._read` reads like any library song:
- `published`: one entry per published rule of severity error or warning; S6c checks the entry's rule on its
  (part, difficulty) has no failing opportunity on the `base` chart and at least one on the `mutated` chart;
- `templates`: one recipe per `kind: rule` mining template, filled from a mined record's combination
  (`combo_of`), so every mined rule (S4b writes `mined.yaml` later) gets its own broken chart;
- `scan`: scan-chart codes with no published rule; together with the `scan` lists on the other entries, every
  chart-content code of `t2.charts.scan.SEVERITY` must appear on the mutated chart and not on the base.
Codes and templates that are not covered are listed in `not_covered` with the reason.

Entry format (`base` and the edits `drop`, `remove`, `add`, applied in that order to a copy of `base`): a
mapping of section name to lines. `{track}` is the entry's .chart section (`HardSingle`), `{expert}` the same
part's Expert section. A line is a string, `{recipe: name}`, or `{line, each: [start, stop, step], when}`;
`each` bounds, `when` and `derive` values are `rules.evaluate` expressions over the combination, `res` and
the derived names so far; numbers are floored to ticks. `.chart` sections not given take `defaults`.
`.mid` lines are `<tick> note <pitch> <len>`, `<tick> lyric <text>` or `<tick> text <text>`; 120 BPM, 4/4.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from t2.style import rules

SPEC_PATH = Path(__file__).with_name("mutations.yaml")
CATCHING = ("error", "warning")
_SECTION = {
    "guitar": "Single",
    "bass": "DoubleBass",
    "rhythm": "DoubleRhythm",
    "guitar_coop": "DoubleGuitar",
    "keys": "Keyboard",
    "drums": "Drums",
}
_MID_TRACK = {"vocals": "PART VOCALS", "harm1": "PART HARM1", "harm2": "PART HARM2"}


def load_spec(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load(Path(path or SPEC_PATH).read_text(encoding="utf-8"))


def section_name(part: str, difficulty: str) -> str:
    """The .chart section of one part x difficulty (`ExpertDoubleBass`), or the .mid track for vocals."""
    if part in _MID_TRACK:
        return _MID_TRACK[part]
    return difficulty.capitalize() + _SECTION[part]


def _floor(v: Any) -> Any:
    return math.floor(v) if isinstance(v, int | float) and not isinstance(v, bool) else v


def _vars(
    spec: Mapping[str, Any],
    entry: Mapping[str, Any],
    part: str,
    diff: str,
    combo: Mapping[str, Any],
) -> dict[str, Any]:
    env: dict[str, Any] = {"res": spec["resolution"], **spec.get("vars", {}), **combo}
    env.update(entry.get("vars", {}))
    for name, expr in (entry.get("derive") or {}).items():
        env[name] = _floor(rules.evaluate(expr, env))
    if part in _SECTION or part in _MID_TRACK:  # song-level entries name their sections directly
        env["track"], env["expert"] = section_name(part, diff), section_name(part, "expert")
    return env


def _lines(
    items: list[Any], env: Mapping[str, Any], spec: Mapping[str, Any], part: str
) -> list[str]:
    out: list[str] = []
    for it in items:
        if isinstance(it, str):
            out.append(it.format_map(env))
        elif "recipe" in it:
            name = it["recipe"]
            if name == "base":
                name = "drum_base" if part == "drums" else "fret_base"
            out += _lines(spec["recipes"][name], env, spec, part)
        else:
            if "when" in it and not rules.evaluate(it["when"], env):
                continue
            if "each" in it:
                a, b, step = (_floor(rules.evaluate(str(x), env)) for x in it["each"])
                out += [it["line"].format_map({**env, "t": t}) for t in range(a, b, step)]
            else:
                out.append(it["line"].format_map(env))
    return out


def _sections(block: Mapping[str, Any] | None, env, spec, part) -> dict[str, list[str]]:
    return {k.format_map(env): _lines(v, env, spec, part) for k, v in (block or {}).items()}


def render(
    entry: Mapping[str, Any],
    which: str,
    *,
    part: str | None = None,
    difficulty: str | None = None,
    combo: Mapping[str, Any] | None = None,
    spec: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, list[str]]]:
    """(format, sections) of the `base` or `mutated` chart of one entry."""
    if which not in ("base", "mutated"):
        raise ValueError(f"which must be base or mutated, not {which!r}")
    spec = spec or load_spec()
    part, diff = part or entry["part"], difficulty or entry.get("difficulty", "none")
    env = _vars(spec, entry, part, diff, combo or {})
    fmt = entry.get("format", "chart")
    secs = copy.deepcopy(spec["defaults"][fmt])
    secs.update(_sections(entry.get("base"), env, spec, part))
    if which == "mutated":
        for name in entry.get("drop", []):
            secs.pop(name.format_map(env), None)
        for name, lines in _sections(entry.get("remove"), env, spec, part).items():
            for line in lines:
                secs[name].remove(line)  # a line the base lacks is a spec error: ValueError
        for name, lines in _sections(entry.get("add"), env, spec, part).items():
            secs.setdefault(name, []).extend(lines)
    return fmt, secs


def chart_text(secs: Mapping[str, list[str]]) -> str:
    return "\n".join(
        f"[{n}]\n{{\n" + "".join(f"  {x}\n" for x in body) + "}" for n, body in secs.items()
    )


def write_mid(secs: Mapping[str, list[str]], path: Path, res: int) -> None:
    import mido

    mid = mido.MidiFile(type=1, ticks_per_beat=res)
    tempo = mido.MidiTrack([mido.MetaMessage("track_name", name="tempo", time=0)])
    tempo += [
        mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0),
        mido.MetaMessage("set_tempo", tempo=500000, time=0),
        mido.MetaMessage("end_of_track", time=0),
    ]
    mid.tracks.append(tempo)
    for name, lines in secs.items():
        events: list[tuple[int, int, Any]] = []
        for line in lines:
            tick, kind, rest = line.split(" ", 2)
            t = int(tick)
            if kind == "note":
                pitch, length = (int(x) for x in rest.split())
                events.append((t, 1, mido.Message("note_on", note=pitch, velocity=100)))
                events.append((t + length, 0, mido.Message("note_off", note=pitch, velocity=0)))
            elif kind in ("lyric", "text"):
                meta = "lyrics" if kind == "lyric" else "text"
                events.append((t, 2, mido.MetaMessage(meta, text=rest)))
            else:
                raise ValueError(f"unknown .mid line {line!r}")
        tr = mido.MidiTrack([mido.MetaMessage("track_name", name=name, time=0)])
        now = 0
        for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
            tr.append(msg.copy(time=t - now))
            now = t
        tr.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(tr)
    mid.save(str(path))


def materialise(entry: Mapping[str, Any], which: str, folder: Path, **kw: Any) -> Path:
    """Write the `base` or `mutated` chart of `entry` into `folder` (created); returns the folder."""
    spec = kw.pop("spec", None) or load_spec()
    fmt, secs = render(entry, which, spec=spec, **kw)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if fmt == "mid":
        write_mid(secs, folder / "notes.mid", spec["resolution"])
    else:
        (folder / "notes.chart").write_text(chart_text(secs), encoding="utf-8")
    (folder / "song.ini").write_text("[song]\nname = mutation\n", encoding="utf-8")
    return folder


def combo_of(record: Mapping[str, Any], checks: list[Any] | None = None) -> dict[str, Any]:
    """The template combination a mined record came from (S4b's records do not store it)."""
    from t2.style import mine

    for c in checks or mine.all_checks():
        if (
            c.template == record.get("template")
            and c.check == record["check"]
            and c.applies_when == record.get("applies_when")
        ):
            return dict(c.combo)
    raise KeyError(f"no template combination matches {record['id']}")


def entry_for(record: Mapping[str, Any], spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The spec entry that breaks one rule record: its published entry, or its template's recipe."""
    spec = spec or load_spec()
    if record["id"].startswith("pub."):
        return next(e for e in spec["published"] if e["rule"] == record["id"])
    return spec["templates"][record["template"]]


def validate_spec(
    spec: Mapping[str, Any], rule_set: rules.RuleSet, templates: list[dict]
) -> list[str]:
    """Every coverage problem (empty = sound): rules, templates and scan-chart codes."""
    from t2.charts.scan import SEVERITY

    errs: list[str] = []
    by_id = rule_set.by_id()
    covered = {e["rule"] for e in spec["published"]}
    for r in rule_set.rules:
        if r["severity"] in CATCHING and r["id"] not in covered:
            errs.append(f"{r['id']}: no mutation")
    for e in spec["published"]:
        r = by_id.get(e["rule"])
        if r is None:
            errs.append(f"{e['rule']}: not a published rule")
            continue
        if e["part"] not in r["instrument"] or e.get("difficulty", "none") not in r["difficulty"]:
            errs.append(f"{e['rule']}: {e['part']}/{e.get('difficulty')} is outside the rule")
    not_cov = spec.get("not_covered", {})
    for t in templates:
        if t["kind"] == "rule" and t["id"] not in spec["templates"]:
            errs.append(f"template {t['id']}: no recipe")
        if t["kind"] == "feature_threshold" and t["id"] not in not_cov.get("templates", {}):
            errs.append(f"template {t['id']}: neither a recipe nor listed in not_covered")
    known = {t["id"] for t in templates}
    errs += [f"template {k}: unknown" for k in spec["templates"] if k not in known]
    claimed = {c for e in [*spec["published"], *spec["scan"]] for c in e.get("scan", [])}
    errs += [f"scan code {c}: unknown" for c in claimed if c not in SEVERITY]
    for code in SEVERITY:
        if code not in claimed and code not in not_cov.get("scan", {}):
            errs.append(f"scan code {code}: neither a mutation nor listed in not_covered")
    return errs
