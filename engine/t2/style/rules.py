"""S4a: the rule record, its schema and a validator (SPEC-chart-style section 4).

A rule is one YAML record. Published rules live in `t2/charts/rules/published.yaml`; S4b adds mined ones in
the same shape. Every record says what one *opportunity* is (`scope`), when the rule applies to it
(`applies_when`) and what must hold (`check`). Both are small Python-syntax expressions over a fixed
vocabulary (`VOCAB`), so a rule is machine-checkable without code per rule: `check_expression` proves an
expression uses only known names and functions, and `evaluate` computes it on a context dict by walking the
syntax tree (no code execution).

Fields (spec section 4, "Every rule records"):
- `id`, `statement`, `instrument` (parts; `["song"]` for, and only for, scope `song`), `difficulty`, `scope`,
  `applies_when`, `check`;
- `params`: the numbers the expressions use (named with their unit, e.g. `min_gap_beats`);
- `threshold`: how many failing opportunities a chart may have before lint reports it (`max_violations`), or
  for mined rules the compliance that classified it (`min_compliance`);
- `severity` (error, warning, info), `strength` (published, mined, guideline, prior: the section 4 table) and
  `status` (`settled`, or `unclear` with `unclear_reason`: a rule nobody should treat as settled);
- `source`: references into the file's `sources` registry, each with the exact passage (`quote`);
- `support`: compliance per stratum, filled by S4b (null until mined);
- `examples`: `real` ones (song alias and time, filled by S4b/S4d) and `synthetic` ones (a context dict and the
  expected outcome). Every published rule carries a synthetic pass and a synthetic fail, and the validator
  evaluates them, so each rule's check is shown to accept and reject what it should (the seed for AC-S4).

Definitions of every vocabulary name are in `VOCAB`; S4b computes them from the event model
(`docs/chart-encoding.md`). Beats are quarter notes; "1/32 note" is 1/8 beat.

The same module checks the mining templates (`templates.yaml`, `validate_templates`): every swept template
expression must pass `check_expression`. Conditioning bins are in `bins.py`.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema
import yaml

PUBLISHED_PATH = Path(__file__).resolve().parents[1] / "charts" / "rules" / "published.yaml"
TEMPLATES_PATH = Path(__file__).with_name("templates.yaml")

PARTS = (
    "guitar",
    "bass",
    "rhythm",
    "guitar_coop",
    "keys",
    "drums",
    "vocals",
    "harm1",
    "harm2",
    "harm3",
)
DIFFICULTIES = ("expert", "hard", "medium", "easy", "none")  # "none": vocals and song-level rules
SCOPES = ("onset", "track", "phrase", "song")
SEVERITIES = ("error", "warning", "info")
STRENGTHS = ("published", "mined", "guideline", "prior")
STATUSES = ("settled", "unclear")
VERDICTS = ("agrees", "partly", "differs", "unsupported")

_COMMON = {
    "part": "part name (PARTS)",
    "difficulty": "difficulty name (DIFFICULTIES)",
    "song_bpm": "song tempo: S3 `bpm_median` of the song (chart tempo as written)",
    "source_format": '"mid" or "chart"',
}

# scope -> name -> definition. Lanes are strings: fret "G" "R" "Y" "B" "O" "open"; drums "K" (kick, 2x
# included), "R", "Y", "B", "G", and with pro cymbal info a cymbal is "Yc" "Bc" "Gc" (a tom keeps the bare
# letter). Disco flip is not resolved here: lanes are as written.
VOCAB: dict[str, dict[str, str]] = {
    "onset": {
        **_COMMON,
        "t_s": "onset time in seconds",
        "bpm": "local tempo at the onset",
        "lanes": "lanes present at this onset (one tick of one track)",
        "prev_lanes": "lanes of the previous onset (empty when none)",
        "has_prev": "there is a previous onset on this track",
        "has_next": "there is a next onset on this track",
        "ioi_prev_beats": "beats from the previous onset to this one (inf when none)",
        "ioi_next_beats": "beats from this onset to the next (inf when none)",
        "ioi_prev_ms": "milliseconds from the previous onset to this one (inf when none)",
        "on_quarter": "the onset sits on a quarter-note beat of the tempo map",
        "grid": 'coarsest grid class the onset sits on, as S3: "4th" "8th" "16th" "32nd" "triplet" "other"',
        "eighth_run": "onsets in the run of exactly-1/8-note spacing that ends here (1 when not in a run)",
        # fret parts
        "chord_size": "distinct lanes at the onset (open counts as one); 1 for a single note",
        "prev_chord_size": "chord_size of the previous onset (0 when none)",
        "kind": '"strum", "hopo" or "tap" after forcing is resolved (docs/chart-encoding.md)',
        "forced_hopo": "the onset is a HOPO because of a forcing marker (.mid force HOPO, .chart flip)",
        "sustain_beats": "longest sustain at the onset after the sustain cutoff, in beats (0 = none)",
        "sustain_ms": "the same in milliseconds",
        "raw_len_beats": "written note length before the cutoff, in beats (.mid note-on to note-off)",
        "chord_len_spread_beats": "longest minus shortest written length among the onset's gems, in beats",
        "gap_after_sustain_beats": "beats from the end of this onset's longest sustain to the next onset",
        "overlaps_next": "some gem here still sounds (after cutoff) when the next onset starts",
        "held_gems": "gems sounding at this onset: its own plus earlier sustains still held",
        "ms_since_sustain_end": "ms since the latest end, at or before this onset, of an earlier non-open "
        "sustain (inf when none)",
        "prev_open_mismatch": "exactly one of this onset and the previous one has an open note",
        "next_open_hopo_or_tap": "the next onset has an open note, HOPO or tap, starting before this "
        "onset's sustain ends (scan-chart's babySustain exception)",
        # drums
        "kick": "the onset has a kick (2x included)",
        "double_kick": "the onset has an Expert+ / 2x kick gem",
        "hands": "non-kick gems at the onset",
        "toms": "tom gems on yellow, blue or green at the onset (pro drums; red not counted)",
        "in_fill": "the onset is inside a drum fill / activation phrase",
        "kicks_in_measure": "kick onsets in the measure that holds this onset",
        "cymbal_eighth_run": "drum cymbal onsets in the run of exactly-1/8-note spacing that ends here",
        "between_timekeeping": "the onset falls strictly between two consecutive cymbal onsets of a "
        "steady cymbal pattern (heuristic; see the rule)",
        "has_cymbal": "the onset has a cymbal gem",
        "hands_in_20ms": "non-kick gems from this onset through every onset starting within 20 ms",
        "hands_in_40ms": "the same within 40 ms",
        "hands_in_60ms": "the same within 60 ms",
        # vocals
        "pitch": "MIDI pitch of a vocal note",
        "pitched": "the vocal note is pitched (not a talkie)",
        "gap_after_note_ms": "ms from this vocal note's end to the next note's start (inf when none)",
        "phrase_start": "the vocal note is the first note of a phrase",
        "lyric": "the vocal note's lyric text",
    },
    "track": {
        **_COMMON,
        "lanes_used": "lanes used anywhere in this part x difficulty",
        "expert_lanes_used": "lanes used in the same part's Expert track",
        "n_onsets": "onsets in the track",
        "identical_to_expert": "the track's notes equal the Expert track's (scan-chart track hash)",
        "has_expert": "the part has an Expert track",
        "n_sp_phrases": "star power phrases on the track",
        "n_fills": "drum fill / activation phrases on the track",
        "span_s": "seconds from the first to the last onset",
    },
    "phrase": {
        **_COMMON,
        "kind": '"star_power", "solo", "fill", "roll", "swell" or "vocal_phrase"',
        "len_beats": "phrase length in beats",
        "n_notes_in": "onsets inside the phrase",
        "overlaps_same_kind": "another phrase of the same kind on the same track overlaps this one",
        "touches_fill": "a star power phrase overlaps or shares a boundary with a drum fill (same track)",
        "overlaps_roll": "a fill overlaps a roll or swell lane",
        "in_drum_solo": "the phrase overlaps a drums solo section",
        "measures_to_end": "measures from the phrase start to the song's last note",
        "n_sp_in": "star power phrases inside this (solo) phrase",
        "fill_end_on_onset": "a fill ends exactly on an onset tick (its activation note)",
    },
    "song": {
        **_COMMON,
        "n_end_events": "[end] events in the song",
        "end_before_last_note": "the first [end] event is before the last note of any track",
        "n_sections": "section events",
        "default_tempo_only": "exactly one tempo (120 BPM) and one time signature (4/4)",
        "misaligned_time_signatures": "time signature events not on a measure start",
        "first_note_s": "time of the first note of any track, seconds",
    },
}

_LANE_SCOPES = {"onset", "track"}


def _upper_first(s: object) -> bool:
    text = str(s)
    first = next((c for c in text if c.isalpha()), "")
    return bool(first) and first.isupper()


FUNCTIONS: dict[str, Any] = {
    "has": None,  # has("G"): lane in `lanes` (bound per context)
    "count": None,  # count("G", "O"): how many of these lanes are in `lanes`
    "prev_has": None,  # prev_has("G"): lane in `prev_lanes`
    "subset": lambda a, b: set(a) <= set(b),
    "abs": abs,
    "min": min,
    "max": max,
    "upper_first": _upper_first,  # first letter of a string is upper case
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_CMPOPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_ALLOWED_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.BinOp,
    ast.Compare,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Call,
    ast.IfExp,
    ast.Tuple,
    *_BINOPS,
    *_CMPOPS,
)


class RuleError(ValueError):
    """A rule file or expression is invalid; `problems` lists every reason."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems[:20]) + (" ..." if len(problems) > 20 else ""))
        self.problems = problems


def check_expression(expr: str, scope: str, params: Iterable[str] = ()) -> list[str]:
    """Problems with `expr` in `scope` (empty when it is valid): syntax, node types, names, functions."""
    if scope not in VOCAB:
        return [f"unknown scope {scope!r}"]
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return [f"syntax error in {expr!r}: {e.msg}"]
    names = set(VOCAB[scope]) | set(params)
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            problems.append(f"{type(node).__name__} not allowed in {expr!r}")
        elif isinstance(node, ast.Constant) and not isinstance(
            node.value, str | int | float | bool
        ):
            problems.append(f"constant {node.value!r} not allowed in {expr!r}")
        elif isinstance(node, ast.Call):
            fn = node.func.id if isinstance(node.func, ast.Name) else None
            if fn not in FUNCTIONS or node.keywords:
                problems.append(f"call {ast.unparse(node.func)} not allowed in {expr!r}")
            elif fn in ("has", "count", "prev_has") and scope not in _LANE_SCOPES:
                problems.append(f"{fn}() needs a lane scope, not {scope!r}")
        elif isinstance(node, ast.Name) and node.id not in names and node.id not in FUNCTIONS:
            problems.append(f"unknown name {node.id!r} in {expr!r} (scope {scope})")
    return problems


def evaluate(expr: str, context: Mapping[str, Any], params: Mapping[str, Any] | None = None) -> Any:
    """Value of `expr` on `context` (then `params`), by walking the syntax tree."""
    env = {**(params or {}), **context}

    def lane_set(name: str) -> set[str]:
        if name not in env:
            raise RuleError([f"context has no value for {name!r}"])
        return set(env[name])

    fns = {
        **FUNCTIONS,
        "has": lambda x: x in lane_set("lanes"),
        "count": lambda *xs: sum(x in lane_set("lanes") for x in xs),
        "prev_has": lambda x: x in lane_set("prev_lanes"),
    }
    return _walk(ast.parse(expr, mode="eval").body, env, fns)


def _walk(node: ast.AST, env: Mapping[str, Any], fns: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise RuleError([f"context has no value for {node.id!r}"])
        v = env[node.id]
        return math.inf if v == "inf" else v
    if isinstance(node, ast.Tuple):
        return tuple(_walk(e, env, fns) for e in node.elts)
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            return all(_walk(v, env, fns) for v in node.values)
        return any(_walk(v, env, fns) for v in node.values)
    if isinstance(node, ast.UnaryOp):
        v = _walk(node.operand, env, fns)
        return (not v) if isinstance(node.op, ast.Not) else -v
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_walk(node.left, env, fns), _walk(node.right, env, fns))
    if isinstance(node, ast.Compare):
        left = _walk(node.left, env, fns)
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _walk(comp, env, fns)
            if not _CMPOPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        branch = node.body if _walk(node.test, env, fns) else node.orelse
        return _walk(branch, env, fns)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        return fns[node.func.id](*(_walk(a, env, fns) for a in node.args))
    raise RuleError([f"cannot evaluate {ast.dump(node)}"])


def outcome(rule: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    """'skip' when the rule does not apply to this opportunity, else 'pass' or 'fail'."""
    params = rule.get("params") or {}
    when = rule.get("applies_when")
    if when and not evaluate(when, context, params):
        return "skip"
    return "pass" if evaluate(rule["check"], context, params) else "fail"


_SOURCE_REF = {
    "type": "object",
    "required": ["ref"],
    "additionalProperties": False,
    "properties": {
        "ref": {"type": "string"},
        "section": {"type": "string"},
        "quote": {"type": "string", "minLength": 10},
        "reading": {"type": "string"},  # how the passage is turned into the check, when not literal
    },
}

_EXAMPLE = {
    "oneOf": [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "song", "time_s"],
            "properties": {
                "kind": {"const": "real"},
                "song": {"type": "string"},
                "time_s": {"type": "number", "minimum": 0},
                "note": {"type": "string"},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["kind", "expect", "context"],
            "properties": {
                "kind": {"const": "synthetic"},
                "expect": {"enum": ["pass", "fail", "skip"]},
                "context": {"type": "object"},
                "note": {"type": "string"},
            },
        },
    ]
}

_LINEAGE = {"enum": ["rock_band", "guitar_hero", "clone_hero", "all"]}

RULE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "id",
        "statement",
        "instrument",
        "difficulty",
        "scope",
        "check",
        "threshold",
        "severity",
        "strength",
        "status",
        "source",
        "support",
        "examples",
    ],
    "properties": {
        "id": {"type": "string", "pattern": r"^(pub|mined)(\.[a-z0-9_]+){2,}$"},
        "statement": {"type": "string", "minLength": 10},
        "instrument": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"enum": [*PARTS, "song"]},
        },
        "difficulty": {
            "type": "array",
            "minItems": 1,
            "uniqueItems": True,
            "items": {"enum": list(DIFFICULTIES)},
        },
        "scope": {"enum": list(SCOPES)},
        "applies_when": {"type": "string", "minLength": 1},
        "check": {"type": "string", "minLength": 1},
        "params": {"type": "object", "additionalProperties": {"type": "number"}},
        "threshold": {
            "type": "object",
            "additionalProperties": False,
            "minProperties": 1,
            "maxProperties": 1,
            "properties": {
                "max_violations": {"type": "integer", "minimum": 0},
                "min_compliance": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
        "severity": {"enum": list(SEVERITIES)},
        "strength": {"enum": list(STRENGTHS)},
        "status": {"enum": list(STATUSES)},
        "unclear_reason": {"type": "string", "minLength": 10},
        "lineage": _LINEAGE,
        "source": {"type": "array", "minItems": 1, "items": _SOURCE_REF},
        "support": {"type": ["object", "null"]},
        "examples": {"type": "array", "items": _EXAMPLE},
        "conflicts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["with", "note"],
                "additionalProperties": False,
                "properties": {"with": {"type": "string"}, "note": {"type": "string"}},
            },
        },
        "template": {"type": "string"},
        "notes": {"type": "string"},
    },
}

_SOURCE_ENTRY = {
    "type": "object",
    "required": ["title", "url", "accessed", "lineage"],
    "additionalProperties": False,
    "properties": {
        "title": {"type": "string"},
        "url": {"type": "string", "pattern": "^https?://"},
        "revision": {"type": "string"},
        "last_edited": {"type": "string"},
        "accessed": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "lineage": _LINEAGE,
        "licence": {"type": "string"},
        "notes": {"type": "string"},
    },
}

FILE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["version", "sources", "rules"],
    "additionalProperties": False,
    "properties": {
        "version": {"const": 1},
        "sources": {"type": "object", "minProperties": 1, "additionalProperties": _SOURCE_ENTRY},
        "format_facts": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "statement", "source"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "pattern": r"^fact(\.[a-z0-9_]+){2,}$"},
                    "statement": {"type": "string"},
                    "source": {"type": "array", "minItems": 1, "items": _SOURCE_REF},
                    "notes": {"type": "string"},
                },
            },
        },
        "rules": {"type": "array", "minItems": 1, "items": {"type": "object"}},
        "strum_claims": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "file", "claim", "verdict", "source", "note"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "pattern": r"^strum\.[a-z0-9_]+$"},
                    "file": {"type": "string"},
                    "claim": {"type": "string", "minLength": 10},
                    "verdict": {"enum": list(VERDICTS)},
                    "source": {"type": "array", "items": _SOURCE_REF},
                    "rules": {"type": "array", "items": {"type": "string"}},
                    "note": {"type": "string"},
                },
            },
        },
    },
}


def validate_rule(rule: Mapping[str, Any], sources: Mapping[str, Any] | None = None) -> list[str]:
    """Every problem with one rule record (schema, expressions, sources, synthetic examples)."""
    rid = rule.get("id", "<no id>") if isinstance(rule, Mapping) else "<not a mapping>"
    validator = jsonschema.Draft202012Validator(RULE_SCHEMA)
    errs = [f"{rid}: {e.json_path}: {e.message}" for e in validator.iter_errors(rule)]
    if errs:
        return errs
    params = rule.get("params") or {}
    for key in ("applies_when", "check"):
        if key in rule:
            errs += [f"{rid}: {p}" for p in check_expression(rule[key], rule["scope"], params)]
    if (rule["scope"] == "song") != (rule["instrument"] == ["song"]):
        errs.append(f"{rid}: instrument ['song'] is for (and only for) scope song")
    if rule["status"] == "unclear" and "unclear_reason" not in rule:
        errs.append(f"{rid}: status unclear needs unclear_reason")
    if rule["status"] == "settled" and "unclear_reason" in rule:
        errs.append(f"{rid}: unclear_reason given on a settled rule")
    published = rule["strength"] == "published"
    if published != rule["id"].startswith("pub."):
        errs.append(f"{rid}: id prefix pub. is for (and only for) published rules")
    for s in rule["source"]:
        if s["ref"] == "mined":
            if published:
                errs.append(f"{rid}: a published rule cannot cite 'mined'")
            continue
        if sources is not None and s["ref"] not in sources:
            errs.append(f"{rid}: source ref {s['ref']!r} is not in the sources registry")
        if "quote" not in s:
            errs.append(f"{rid}: source {s['ref']!r} has no quote (the exact passage)")
    synthetic = [e for e in rule["examples"] if e["kind"] == "synthetic"]
    if published and not {"pass", "fail"} <= {e["expect"] for e in synthetic}:
        errs.append(f"{rid}: a published rule needs a synthetic pass and a synthetic fail example")
    if errs:
        return errs
    for i, ex in enumerate(synthetic):
        try:
            got = outcome(rule, ex["context"])
        except (RuleError, TypeError, ZeroDivisionError) as e:
            errs.append(f"{rid}: synthetic example {i} cannot be evaluated: {e}")
            continue
        if got != ex["expect"]:
            errs.append(f"{rid}: synthetic example {i} gives {got}, expected {ex['expect']}")
    return errs


@dataclass
class RuleSet:
    """A loaded, validated rule file."""

    path: Path
    sources: dict[str, Any]
    rules: list[dict[str, Any]]
    format_facts: list[dict[str, Any]] = field(default_factory=list)
    strum_claims: list[dict[str, Any]] = field(default_factory=list)

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {r["id"]: r for r in self.rules}

    def for_part(self, part: str, difficulty: str) -> list[dict[str, Any]]:
        return [r for r in self.rules if part in r["instrument"] and difficulty in r["difficulty"]]


def validate_file(data: Any) -> list[str]:
    """Every problem with a whole rule file (as loaded from YAML)."""
    validator = jsonschema.Draft202012Validator(FILE_SCHEMA)
    errs = [f"file: {e.json_path}: {e.message}" for e in validator.iter_errors(data)]
    if errs:
        return errs
    sources = data["sources"]
    ids: set[str] = set()
    for rule in data["rules"]:
        errs += validate_rule(rule, sources)
        rid = rule.get("id")
        if rid in ids:
            errs.append(f"{rid}: duplicate id")
        ids.add(rid)
    for item in data.get("format_facts", []) + data.get("strum_claims", []):
        for s in item["source"]:
            if s["ref"] not in sources:
                errs.append(f"{item['id']}: source ref {s['ref']!r} is not in the sources registry")
            if "quote" not in s:
                errs.append(f"{item['id']}: source {s['ref']!r} has no quote")
        for rid in item.get("rules", []):
            if rid not in ids:
                errs.append(f"{item['id']}: names unknown rule {rid!r}")
    for rule in data["rules"]:
        for c in rule.get("conflicts", []):
            if c["with"].startswith("pub.") and c["with"] not in ids:
                errs.append(f"{rule['id']}: conflict names unknown rule {c['with']!r}")
    return errs


_TEMPLATE_KINDS = ("rule", "prior", "feature_threshold")
_NEEDS = ("event", "features", "audio")


def _fill(expr: str, combo: Mapping[str, Any]) -> str:
    return expr.format(**combo)


def _combos(sweep: Mapping[str, list[Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{}]
    for name, values in sweep.items():
        out = [{**c, name: v} for c in out for v in values]
    return out


def validate_templates(
    data: Any, rules: RuleSet | None = None, dimensions: Iterable[str] = ()
) -> list[str]:
    """Every problem with a templates file: fields per kind, and every swept expression is valid."""
    if not isinstance(data, Mapping) or data.get("version") != 1 or not data.get("templates"):
        return ["templates: not a version 1 mapping with templates"]
    errs: list[str] = []
    rule_ids = set(rules.by_id()) if rules else None
    claim_ids = {c["id"] for c in rules.strum_claims} if rules else None
    dims = set(dimensions) | {"section_type"}
    seen: set[str] = set()
    for t in data["templates"]:
        tid = t.get("id", "<no id>")
        if tid in seen:
            errs.append(f"{tid}: duplicate id")
        seen.add(tid)
        for key in ("spec", "kind", "instrument", "difficulty", "needs"):
            if not t.get(key):
                errs.append(f"{tid}: missing {key}")
        if t.get("kind") not in _TEMPLATE_KINDS or t.get("needs") not in _NEEDS:
            errs.append(f"{tid}: kind must be one of {_TEMPLATE_KINDS}, needs one of {_NEEDS}")
            continue
        if not set(t["instrument"]) <= {*PARTS, "song"} or not set(t["difficulty"]) <= set(
            DIFFICULTIES
        ):
            errs.append(f"{tid}: unknown instrument or difficulty")
        if t["kind"] == "rule":
            if t.get("scope") not in SCOPES or not t.get("expression") or not t.get("sweep"):
                errs.append(f"{tid}: a rule template needs scope, expression and sweep")
                continue
            for combo in _combos(t["sweep"]):
                for key in ("applies_when", "expression"):
                    if key in t:
                        try:
                            expr = _fill(t[key], combo)
                        except (KeyError, IndexError) as e:
                            errs.append(f"{tid}: {key} placeholder {e} not in sweep")
                            continue
                        errs += [f"{tid} {combo}: {p}" for p in check_expression(expr, t["scope"])]
        elif not t.get("features"):
            errs.append(f"{tid}: a {t['kind']} template needs features")
        if t["kind"] == "feature_threshold" and (
            t.get("op") not in (">=", "<=") or not (t.get("sweep") or {}).get("value")
        ):
            errs.append(f"{tid}: feature_threshold needs op >= or <= and sweep.value")
        bad_dims = set(t.get("conditioning") or []) - dims
        if dimensions and bad_dims:
            errs.append(f"{tid}: unknown conditioning {sorted(bad_dims)}")
        if rule_ids is not None:
            errs += [
                f"{tid}: unknown rule {r}" for r in t.get("published", []) if r not in rule_ids
            ]
            errs += [
                f"{tid}: unknown claim {c}" for c in t.get("strum_claims", []) if c not in claim_ids
            ]
        for g in t.get("guidance", []):
            if rules and g.get("ref") not in rules.sources or len(str(g.get("quote", ""))) < 10:
                errs.append(f"{tid}: guidance needs a known ref and a quote")
        banned = {d["feature"] for d in data.get("do_not_mine", [])}
        errs += [
            f"{tid}: mines {f}, which is do_not_mine" for f in t.get("features", []) if f in banned
        ]
    if rules is not None:
        for r in rules.rules:
            if "template" in r and r["template"] not in seen:
                errs.append(f"{r['id']}: names unknown template {r['template']!r}")
    return errs


def load_templates(
    path: Path | None = None, rules: RuleSet | None = None, dimensions: Iterable[str] = ()
) -> list[dict[str, Any]]:
    """Load and check templates.yaml; RuleError lists every problem."""
    data = yaml.safe_load(Path(path or TEMPLATES_PATH).read_text(encoding="utf-8"))
    errs = validate_templates(data, rules, dimensions)
    if errs:
        raise RuleError(errs)
    return data["templates"]


def load_rules(path: Path | None = None) -> RuleSet:
    """Load and validate a rule file; raise RuleError listing every problem."""
    p = Path(path or PUBLISHED_PATH)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    errs = validate_file(data)
    if errs:
        raise RuleError(errs)
    return RuleSet(
        path=p,
        sources=data["sources"],
        rules=data["rules"],
        format_facts=data.get("format_facts", []),
        strum_claims=data.get("strum_claims", []),
    )
