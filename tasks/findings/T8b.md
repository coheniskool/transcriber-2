# T8b findings: JSON Schema, validator, serialiser, fixtures

## Built
- `engine/t2/schema/io.py`: serialiser, schema generator, two-layer validator, atomic `dump` / validating `load`.
- `engine/t2/schema/analysis.schema.json`: generated schema (draft 2020-12, 1712 lines), committed for T24's TypeScript generation; a test fails if it drifts from `json_schema()`.
- `t2 schema export [--out PATH]` in `engine/t2/cli.py` (stdout when `--out` is omitted).
- Fixtures `engine/tests/fixtures/analysis/minimal.json` (hand-built) and `skeleton.json` (every field `pending`, generated once from the dataclasses).
- `engine/tests/unit/test_schema_io.py`: 36 tests (suite 213 -> 249 passed). 20 corrupted copies, each asserting the JSON path and a message fragment.
- Dependency: `jsonschema` (MIT) via `uv add`.

## `t2.schema.io` API
- `to_dict(obj)` / `from_dict(tp, data)`: dataclass tree <-> JSON types; `from_dict` takes `Detected[Key]`-style generics and raises `SchemaError`.
- `json_schema() -> dict`, `schema_text() -> str` (the committed form), `SCHEMA_PATH`.
- `validate(data) -> list[str]`: version major, then structural (JSON Schema), then semantic; every string starts with its JSON path.
- `dump(af, path)` (UTF-8, indent 2, trailing newline, temp file + `os.replace`); `load(path) -> AnalysisFile` (validates first).
- `SchemaError(errors)`, with `.errors`.

## Behaviour worth knowing
- Layers short-circuit: a wrong major returns only the version error; structural errors suppress semantic checks (the semantic walk assumes a well-formed document).
- Semantic rules apply by field name across all dataclasses: `confidence`/`score` in 0..1, `pitch`/`velocity` in 0..127, and `onset offset time start end duration seconds` >= 0. Ordering checks cover Note, Span, Chord, ReviewSpan, plus Section and Lyric (extra, same rule).
- `from_dict` accepts a whole-number float for an int field (`json.loads` of `1.0`), so what the schema accepts also loads.
- `dump` does not validate; `load` does.

## Surprises
- `to_dict` is not literally `asdict`: it converts enum keys/values explicitly, but the output is equal to `json.loads(json.dumps(asdict(obj)))` (tested).
- jsonschema reports a bad `parts` key as two errors (`parts.banjo: 'by' is a required property` plus the `propertyNames` enum error); both are kept.
- No defect found in `events.py` / `analysis.py`; no change made to them.

## Not done
- No `default` values in the schema: `required` already says which fields may be omitted, and the generator would have to evaluate default factories.
- Schema `$id` is a placeholder (`transcriber.invalid`); no URL is published anywhere.
- Literal aliases (`Part`, `StemName`) are inlined as enums rather than named `$defs`, since the alias name is not recoverable from the type; T24 may want names, which would need a small registry.
- `Track` content is not checked against its part (drums with `notes`, etc.); ADR-008 does not state such a rule.
- `plan.md` / `todo.md` untouched, per the brief.
