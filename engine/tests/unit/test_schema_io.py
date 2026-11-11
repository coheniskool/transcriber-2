"""T8b: analysis.json JSON Schema, validator, serialiser (ADR-008 items 7 and 8)."""

import copy
import dataclasses
import json
from pathlib import Path

import jsonschema
import pytest

from t2.cli import main
from t2.schema import io
from t2.schema.analysis import AnalysisFile, Detected, Key
from t2.schema.events import NoteFlag, SpanKind

FIXTURES = Path(__file__).parent.parent / "fixtures" / "analysis"
MINIMAL = FIXTURES / "minimal.json"
SKELETON = FIXTURES / "skeleton.json"


def _data(path: Path = MINIMAL) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ── fixtures validate and round-trip ────────────────────────────────────────────


@pytest.mark.parametrize("path", [MINIMAL, SKELETON], ids=lambda p: p.name)
def test_fixture_validates(path):
    assert io.validate(_data(path)) == []


def test_skeleton_is_all_pending():
    af = io.load(SKELETON)
    detected = [af.song.tuning, af.song.tempo, af.song.key, af.song.chords, af.song.sections]
    detected += [af.song.lyrics, *af.stems.values(), *af.parts.values()]
    assert detected and all(d.status == "pending" and d.value is None for d in detected)


def test_minimal_exercises_the_model():
    af = io.load(MINIMAL)
    assert af.song.tempo.value.resolution == 192
    assert af.stems["keys"].value.model_stem == "other"
    drums, guitar = af.parts["drums"].value, af.parts["guitar"].value
    assert drums.hits[2].cymbal is True and drums.hits[2].flags == (NoteFlag.CYMBAL_MARKER,)
    assert guitar.notes[1].flags == (NoteFlag.FORCE_FLIP,) and guitar.notes[1].kind == "hopo"
    assert af.parts["vocals"].value.spans[0].kind is SpanKind.PHRASE
    assert af.parts["bass"].status == "failed" and af.parts["bass"].remedy
    assert af.parts["harm1"].status == "pending"
    assert (
        af.parts["harm2"].checks and af.review and [s.hit for s in af.run.stages] == [False, True]
    )


def test_round_trip_is_lossless_and_text_stable(tmp_path):
    first = io.load(MINIMAL)
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    io.dump(first, p1)
    second = io.load(p1)
    assert second == first
    io.dump(second, p2)
    assert p1.read_bytes() == p2.read_bytes()
    assert p1.read_text(encoding="utf-8").endswith("}\n")


def test_to_dict_matches_asdict_json():
    af = io.load(MINIMAL)
    assert io.to_dict(af) == json.loads(json.dumps(dataclasses.asdict(af)))
    assert json.loads(json.dumps(io.to_dict(af))) == io.to_dict(af)  # only JSON types


def test_from_dict_rebuilds_exact_types():
    af = io.from_dict(AnalysisFile, io.to_dict(io.load(MINIMAL)))
    note = af.parts["guitar"].value.notes[1]
    assert isinstance(note.flags, tuple) and isinstance(note.flags[0], NoteFlag)
    assert isinstance(af.parts["drums"].value.spans[0].kind, SpanKind)
    assert isinstance(af.song.tempo.value.resolution, int)
    assert isinstance(af.song.key.value, Key)
    assert isinstance(af.song.key, Detected)
    assert isinstance(af.source.duration, float)


def test_dump_leaves_no_temp_files(tmp_path):
    io.dump(io.load(MINIMAL), tmp_path / "analysis.json")
    assert [p.name for p in tmp_path.iterdir()] == ["analysis.json"]


def test_load_rejects_non_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(io.SchemaError, match="not valid JSON"):
        io.load(bad)


# ── corrupted copies are rejected with a useful path ────────────────────────────


def _mutate(fn):
    data = copy.deepcopy(_data())
    fn(data)
    return data


def _set(path, value):
    def apply(d):
        node = d
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return apply


def _delete(path):
    def apply(d):
        node = d
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return apply


CORRUPTIONS = {
    "unknown_field": (_set(["song", "key", "flavour"], "x"), "song.key: ", "flavour"),
    "unknown_nested_field": (
        _set(["parts", "drums", "value", "hits", 0, "colour"], 1),
        "parts.drums.value.hits[0]: ",
        "colour",
    ),
    "wrong_enum_status": (_set(["song", "key", "status"], "done"), "song.key.status: ", "done"),
    "wrong_enum_flag": (
        _set(["parts", "guitar", "value", "notes", 1, "flags", 0], "wobble"),
        "parts.guitar.value.notes[1].flags[0]: ",
        "wobble",
    ),
    "wrong_part_name": (_set(["parts", "banjo"], {}), "parts: ", "banjo"),
    "missing_required": (_delete(["source", "sample_rate"]), "source: ", "sample_rate"),
    "wrong_type": (_set(["source", "channels"], "two"), "source.channels: ", "two"),
    "ok_with_null_value": (
        _set(["song", "key", "value"], None),
        "song.key.value: ",
        "requires a non-null value",
    ),
    "pending_with_value": (
        _set(["parts", "harm1", "value"], {"part": "harm1"}),
        "parts.harm1.value: ",
        "requires a null value",
    ),
    "failed_without_error": (
        _delete(["parts", "bass", "error"]),
        "parts.bass.error: ",
        "requires an error",
    ),
    "confidence_too_high": (
        _set(["parts", "drums", "value", "hits", 3, "confidence"], 1.5),
        "parts.drums.value.hits[3].confidence: ",
        "1.5 not in 0..1",
    ),
    "negative_time": (
        _set(["song", "chords", "value", 0, "start"], -1.0),
        "song.chords.value[0].start: ",
        ">= 0",
    ),
    "pitch_out_of_range": (
        _set(["parts", "keys", "value", "notes", 0, "pitch"], 128),
        "parts.keys.value.notes[0].pitch: ",
        "0..127",
    ),
    "offset_before_onset": (
        _set(["parts", "keys", "value", "notes", 1, "offset"], 0.1),
        "parts.keys.value.notes[1].offset: ",
        "< onset",
    ),
    "span_end_before_start": (
        _set(["parts", "drums", "value", "spans", 0, "end"], 13.0),
        "parts.drums.value.spans[0].end: ",
        "< start",
    ),
    "chord_end_before_start": (
        _set(["song", "chords", "value", 1, "end"], 1.0),
        "song.chords.value[1].end: ",
        "< start",
    ),
    "review_end_before_start": (_set(["review", 0, "end"], 1.0), "review[0].end: ", "< start"),
    "note_without_pitch_or_lane": (
        _set(["parts", "keys", "value", "notes", 0, "pitch"], None),
        "parts.keys.value.notes[0]: ",
        "pitch or a lane",
    ),
    "wrong_major_version": (_set(["schema_version"], "2.0"), "schema_version: ", "major 2"),
    "part_key_mismatch": (
        _set(["parts", "keys", "value", "part"], "guitar"),
        "parts.keys.value.part: ",
        "!= part key 'keys'",
    ),
}


@pytest.mark.parametrize("name", CORRUPTIONS)
def test_corrupted_copy_is_rejected_with_path(name):
    mutate, prefix, fragment = CORRUPTIONS[name]
    errors = io.validate(_mutate(mutate))
    assert any(e.startswith(prefix) and fragment in e for e in errors), errors


def test_corrupted_file_raises_schema_error_listing_all(tmp_path):
    data = _mutate(_set(["source", "channels"], "two"))
    data["review"][0]["end"] = 1.0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(io.SchemaError) as exc:
        io.load(bad)
    assert any("source.channels" in e for e in exc.value.errors)


def test_semantic_errors_are_all_reported():
    data = _mutate(_set(["review", 0, "end"], 1.0))
    data["parts"]["drums"]["value"]["hits"][0]["confidence"] = -0.2
    errors = io.validate(data)
    assert len(errors) == 2


def test_validate_rejects_non_object():
    assert io.validate([]) == ["$: expected an object, got list"]  # type: ignore[arg-type]


# ── the schema itself ───────────────────────────────────────────────────────────


def test_committed_schema_matches_generated():
    assert io.SCHEMA_PATH.read_text(encoding="utf-8") == io.schema_text()


def test_json_schema_is_valid_draft_2020_12():
    schema = io.json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_schema_is_strict_and_names_generics():
    schema = io.json_schema()
    defs = schema["$defs"]
    assert {"Detected_Key", "Detected_list_Chord", "Detected_Track", "Detected_TempoMap"} <= set(
        defs
    )
    objects = [d for d in defs.values() if d.get("type") == "object"]
    assert objects and all(d["additionalProperties"] is False for d in objects)
    assert "status" not in defs["Detected_Key"]["required"]
    assert "by" in defs["Detected_Key"]["required"]
    assert defs["NoteFlag"]["enum"][0] == "force_flip"
    parts = defs["AnalysisFile"]["properties"]["parts"]
    assert (
        "banjo" not in parts["propertyNames"]["enum"] and "drums" in parts["propertyNames"]["enum"]
    )
    assert defs["Provenance"]["properties"]["settings"] == {"type": "object"}


def test_cli_schema_export(tmp_path, capsys):
    out = tmp_path / "nested" / "analysis.schema.json"
    assert main(["schema", "export", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == io.schema_text()
    assert main(["schema", "export"]) == 0
    assert capsys.readouterr().out.endswith(io.schema_text())
