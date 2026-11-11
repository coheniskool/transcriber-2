"""T8a: the schema dataclasses import, generics resolve, and tick/time conversion round-trips."""

from dataclasses import fields

import pytest

from t2.schema import (
    SCHEMA_VERSION,
    AnalysisFile,
    Chord,
    Detected,
    Key,
    Provenance,
    TempoChange,
    TempoMap,
    Track,
    field_types,
)


def test_schema_version_is_major_minor():
    major, minor = SCHEMA_VERSION.split(".")
    assert major.isdigit() and minor.isdigit()
    assert AnalysisFile.__dataclass_fields__["schema_version"].default == SCHEMA_VERSION


def test_detected_generic_resolves():
    assert field_types(Detected[Key])["value"] == Key | None
    assert field_types(Detected[list[Chord]])["value"] == list[Chord] | None
    assert field_types(Detected[Track])["by"] is Provenance


def test_every_field_has_a_resolved_type():
    for name, tp in field_types(AnalysisFile).items():
        assert not isinstance(tp, str), name


def test_detected_defaults_to_pending_without_value():
    d = Detected(by=Provenance("v1.key"))
    assert d.status == "pending" and d.value is None and d.checks == []


def test_tick_time_round_trip_across_tempo_change():
    tm = TempoMap(tempos=[TempoChange(0.0, 120.0, 0), TempoChange(2.0, 60.0, 768)], resolution=192)
    assert tm.seconds_at(384) == pytest.approx(1.0)
    assert tm.seconds_at(960) == pytest.approx(3.0)
    for tick in (0, 1, 191, 767, 768, 769, 5000):
        assert tm.tick_at(tm.seconds_at(tick)) == tick


def test_tick_conversion_defaults_to_120_bpm_and_needs_resolution():
    assert TempoMap(resolution=480).seconds_at(480) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        TempoMap().seconds_at(0)


def test_track_lists_are_independent():
    a, b = Track(part="drums"), Track(part="drums")
    a.hits.append(None)  # type: ignore[arg-type]
    assert b.hits == [] and [f.name for f in fields(Track)][:2] == ["part", "difficulty"]
