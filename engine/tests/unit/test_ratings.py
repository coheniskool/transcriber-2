"""R12: code order, selection, play order, split, damage writers, sheet and ingest. No GPU, no library.

Rating values below are test inputs for the parser; no real rating exists until Aaron fills the sheet.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import mido
import numpy as np
import pytest

from t2.ratings import damage, ingest, plan, sheet
from t2.ratings.build import clean_text, leak_check, scrub_chart, scrub_ini

# ── plan ───────────────────────────────────────────────────────────────────────

IDS = [f"Songs/song {i:02d}" for i in range(38)]


def tiers_for(ids, seed=0, n1=10):
    rng = np.random.default_rng(seed)
    t = {i: 2 + int(rng.integers(0, 2)) for i in ids}
    for i in rng.permutation(ids)[:n1]:
        t[i] = 1
    return t


def test_order_is_deterministic_and_input_order_free():
    a = plan.fix_order(IDS)
    b = plan.fix_order(list(reversed(IDS)))
    assert a == b
    assert sorted(a) == sorted(IDS)
    assert plan.fix_order(IDS, seed=1) != a


def test_order_manifest_hash_and_tamper():
    m = plan.order_manifest(plan.fix_order(IDS))
    assert plan.order_from_manifest(m) == plan.fix_order(IDS)
    assert m["order"][0]["k"] == "K01" and m["n"] == 38
    bad = json.loads(json.dumps(m))
    bad["order"][0]["id"], bad["order"][1]["id"] = bad["order"][1]["id"], bad["order"][0]["id"]
    with pytest.raises(plan.PlanError):
        plan.order_from_manifest(bad)


def test_order_manifest_carries_no_tier():
    m = plan.order_manifest(plan.fix_order(IDS))
    assert set(m["order"][0]) == {"k", "id"}


def test_order_does_not_depend_on_tiers():
    """Tiers are only read by `select`, after the order is fixed."""
    m = plan.order_manifest(plan.fix_order(IDS))
    s1 = plan.select(m, tiers_for(IDS, 1))
    s2 = plan.select(m, tiers_for(IDS, 2))
    assert s1.order_sha256 == s2.order_sha256 == m["sha256"]


def test_select_follows_the_r9_rule():
    order = plan.fix_order(IDS)
    m = plan.order_manifest(order)
    tiers = tiers_for(IDS)
    sel = plan.select(m, tiers)
    t1_in_order = [i for i in order if tiers[i] == 1]
    assert [i for i, _ in sel.damaged] == t1_in_order[-3:]
    assert {k for _, k in sel.damaged} == set(plan.DAMAGE_KINDS)
    rest = [i for i in order if i not in t1_in_order[-3:]]
    assert sel.rated == rest[:16]
    assert sel.repeat_id in sel.rated
    assert not {i for i, _ in sel.damaged} & set(sel.rated)
    assert sum(sel.tier_counts_rated.values()) == 16


def test_select_is_seeded_and_reproducible():
    m = plan.order_manifest(plan.fix_order(IDS))
    t = tiers_for(IDS)
    assert plan.select(m, t).as_dict() == plan.select(m, t).as_dict()
    assert plan.select(m, t, seed=5).repeat_id in plan.select(m, t, seed=5).rated


def test_select_reports_thin_tier_and_does_not_redraw():
    m = plan.order_manifest(plan.fix_order(IDS))
    first4 = plan.fix_order(IDS)[:4]
    t = {i: (1 if i in first4 else 2) for i in IDS}
    sel = plan.select(m, t)
    assert any("Tier 3" in w for w in sel.warnings)
    assert len(sel.rated) == 16


def test_select_needs_three_tier1():
    m = plan.order_manifest(plan.fix_order(IDS))
    with pytest.raises(plan.PlanError):
        plan.select(m, {i: 2 for i in IDS})


@pytest.mark.parametrize("seed", [20261201, 1, 2, 3, 4])
def test_play_order_gap_and_codes(seed):
    m = plan.order_manifest(plan.fix_order(IDS, seed), seed)
    sel = plan.select(m, tiers_for(IDS, 3), seed)
    plays = plan.play_order(sel, seed)
    assert [p.code for p in plays] == [f"R{n:02d}" for n in range(1, 21)]
    kinds = [p.kind for p in plays]
    assert kinds.count("real") == 16 and kinds.count("damaged") == 3 and kinds.count("repeat") == 1
    rep = next(p for p in plays if p.kind == "repeat")
    first = next(p for p in plays if p.id == rep.id and p.kind == "real")
    assert rep.repeat_of == first.code
    assert rep.n - first.n >= plan.MIN_REPEAT_GAP
    assert plan.play_order(sel, seed) == plays


def test_split_halves_repeat_pair_together_and_strata_spread():
    m = plan.order_manifest(plan.fix_order(IDS))
    t = tiers_for(IDS, 4)
    sel = plan.select(m, t)
    plays = plan.play_order(sel)
    half = plan.split_halves(plays, t)
    assert set(half) == {p.code for p in plays}
    rep = next(p for p in plays if p.kind == "repeat")
    assert half[rep.code] == half[rep.repeat_of]
    units = [p for p in plays if p.kind != "repeat"]
    na = sum(half[p.code] == "A" for p in units)
    assert abs(na - (len(units) - na)) <= 1
    dam = [half[p.code] for p in plays if p.kind == "damaged"]
    assert set(dam) == {"A", "B"}
    assert plan.split_halves(plays, t) == half


# ── damage writers ─────────────────────────────────────────────────────────────

PPQ = 480


def write_mid(path: Path, tempo_us=500000):
    mf = mido.MidiFile(ticks_per_beat=PPQ, type=1)
    tempo = mido.MidiTrack()
    tempo.append(mido.MetaMessage("track_name", name="TEMPO TRACK", time=0))
    tempo.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    tempo.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    mf.tracks.append(tempo)
    d = mido.MidiTrack()
    d.append(mido.MetaMessage("track_name", name="PART DRUMS", time=0))
    t = 0
    # 40 beats: kick on 1, snare on 3, yellow on every beat; Hard copy at 84/85; a tom marker
    for beat in range(40):
        lane = {0: 96, 2: 97}.get(beat % 4)
        notes = [98] + ([lane] if lane is not None else [])
        for n in notes:
            d.append(mido.Message("note_on", note=n, velocity=100, time=0))
        d.append(mido.Message("note_on", note=84, velocity=100, time=0))
        for n in (*notes, 84):
            d.append(mido.Message("note_off", note=n, velocity=0, time=60 if n == notes[0] else 0))
        d.append(mido.Message("note_on", note=110, velocity=100, time=0))
        d.append(mido.Message("note_off", note=110, velocity=0, time=PPQ - 60))
        t += PPQ
    mf.tracks.append(d)
    mf.save(str(path))


def events_of(folder: Path):
    from t2.gate.events import read_events

    return read_events(folder, "drums")[0]


@pytest.fixture
def song(tmp_path):
    f = tmp_path / "src"
    f.mkdir()
    write_mid(f / "notes.mid")
    return f


def test_drift_scales_times_by_one_percent(song, tmp_path):
    out = tmp_path / "d"
    out.mkdir()
    damage.write_drift(song / "notes.mid", out / "notes.mid", 0.01)
    a, b = events_of(song), events_of(out)
    assert len(a) == len(b) == 40
    assert np.allclose(b.t, a.t * 1.01, atol=1e-3)
    assert b.lanes == a.lanes


def test_swap_exchanges_kick_and_snare_only_on_expert(song, tmp_path):
    out = tmp_path / "s"
    out.mkdir()
    damage.write_swap(song / "notes.mid", out / "notes.mid")
    a, b = events_of(song), events_of(out)
    sw = {0: 1, 1: 0}
    assert b.lanes == [frozenset(sw.get(x, x) for x in ls) for ls in a.lanes]
    assert np.allclose(a.t, b.t)


def test_delete_removes_the_range_and_nothing_else(song, tmp_path):
    out = tmp_path / "x"
    out.mkdir()
    n = damage.write_delete(song / "notes.mid", out / "notes.mid", 5.0, 9.99)
    a, b = events_of(song), events_of(out)
    keep = (a.t < 5.0) | (a.t > 9.99)
    assert len(b) == int(keep.sum())
    assert np.allclose(b.t, a.t[keep])
    assert n >= int((~keep).sum())  # also removed the Hard-difficulty gems in the range
    # markers survive: the file still has its tom marker notes
    mf = mido.MidiFile(str(out / "notes.mid"))
    assert any(m.type == "note_on" and m.note == 110 for m in mf.tracks[1])


class FakeSig:
    def __init__(self, n=700):
        self.n = n

    def active(self, floor_db=-30.0):
        return np.ones(self.n, bool)


@pytest.mark.parametrize("kind", plan.DAMAGE_KINDS)
def test_make_damaged_reads_back_as_mutated(song, tmp_path, kind):
    out = tmp_path / f"{kind}.mid"
    mutated, _details = damage.make_damaged(song, out, kind, FakeSig())
    probe = tmp_path / f"probe-{kind}"
    probe.mkdir()
    (probe / "notes.mid").write_bytes(out.read_bytes())
    assert damage.verify(mutated, probe) == []
    base = events_of(song)
    if kind == "delete_15pct":
        assert 0.10 * len(base) < len(base) - len(mutated) < 0.25 * len(base)


def test_damage_refuses_chart_files(tmp_path):
    (tmp_path / "notes.chart").write_text("[Song]\n{\n}\n")
    with pytest.raises(damage.DamageError):
        damage.write_drift(tmp_path / "notes.chart", tmp_path / "o.mid")


def test_verify_detects_a_difference(song, tmp_path):
    out = tmp_path / "d"
    out.mkdir()
    damage.write_swap(song / "notes.mid", out / "notes.mid")
    assert damage.verify(events_of(song), out)  # swapped vs original: lanes differ


# ── scrubbing ──────────────────────────────────────────────────────────────────

INI = """[song]
name = Some Song
artist = <color=red>Band</color>
album = Hidden Album
genre = Rock
year = 1999
charter = Neversoft
icon = ghwtdlc
frets = Neversoft
loading_phrase = visit us
banner_link_a = http://x
link_name_a = Homepage
delay = 120
five_lane_drums = True
pro_drums = True
song_length = 1000
"""


def test_scrub_ini_removes_identity_and_keeps_play_settings():
    out = scrub_ini(INI, "R07", "Some Song")
    low = out.lower()
    for gone in ("neversoft", "ghwtdlc", "hidden album", "1999", "homepage", "loading_phrase", "genre"):
        assert gone not in low
    assert "name = R07 - Some Song" in out
    assert "artist = Band" in out
    for kept in ("delay = 120", "five_lane_drums = True", "pro_drums = True", "song_length = 1000"):
        assert kept in out


def test_scrub_ini_adds_name_when_missing():
    assert "name = R01 - T" in scrub_ini("[song]\nartist = A\n", "R01", "T")


def test_scrub_chart_drops_charter_lines():
    txt = '[Song]\n{\n  Name = "A"\n  Charter = "Bob"\n  Album = "X"\n  Resolution = 192\n}\n[SyncTrack]\n{\n  0 = B 120000\n}\n'
    out = scrub_chart(txt)
    assert "Bob" not in out and "Album" not in out
    assert "Resolution = 192" in out and "0 = B 120000" in out


def test_leak_check_finds_charter(tmp_path):
    (tmp_path / "song.ini").write_text("[song]\nname = x\ncharter = Neversoft\n")
    assert leak_check(tmp_path, ["neversoft"])
    assert not leak_check(tmp_path, ["someoneelse"])


def test_clean_text_strips_colour_tags():
    assert clean_text("<color=#e091ff>Itz</color><color=#b700ff>Hallbert</color>") == "ItzHallbert"


# ── sheet and ingest ───────────────────────────────────────────────────────────


def make_plays(tmp_path) -> list[dict]:
    rows = []
    for n in range(1, 21):
        rows.append(
            {"play_no": str(n), "code": f"R{n:02d}", "kind": "real", "id": f"Songs/s{n}", "damage": "",
             "repeat_of": ""}
        )  # fmt: skip
    rows[4].update(kind="damaged", damage="swap_kick_snare", id="Songs/s5")
    rows[18].update(kind="repeat", id="Songs/s4", repeat_of="R04")
    rows[3]["id"] = "Songs/s4"
    return rows


@pytest.fixture
def root(tmp_path):
    plays = make_plays(tmp_path)
    r = tmp_path / "ratings"
    (r / "r12" / "private").mkdir(parents=True)
    with (r / "r12" / "private" / "plays.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(plays[0]))
        w.writeheader()
        w.writerows(plays)
    return r


def written_sheet(tmp_path, plays):
    p = tmp_path / sheet.SHEET_NAME
    sheet.write_sheet(
        p, [{"play_no": q["play_no"], "code": q["code"], "artist": "A", "title": f"T{q['code']}"} for q in plays], "X:/Songs"
    )
    return p


def fill(path: Path, fn):
    """Fill the blank cells of a written sheet with test values from `fn(code) -> dict`."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    rows = list(csv.reader(lines))
    hdr = next(i for i, r in enumerate(rows) if r and r[0] == "play_no")
    head = rows[hdr]
    for r in rows[hdr + 1 :]:
        vals = fn(r[1])
        for k, v in vals.items():
            r[head.index(k)] = str(v)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows(rows)


def full(code, **over):
    v = {"sync": 4, "completeness": 4, "kit_mapping": 3, "pattern_feel": 5, "playability": 4,
         "trust": "yes", "familiarity": "heard it"}  # fmt: skip
    return {**v, **over}


def test_sheet_text_has_the_required_statements(tmp_path):
    text = "\n".join(sheet.instruction_lines(20, "X:/Songs"))
    low = text.lower()
    assert "daytime only" in low
    assert "4-lane" in low and "no cymbal pads" in low and "2x kick off" in low
    assert "do not judge cymbal versus tom" in low
    assert "whole numbers" in low and "reply format" in low
    assert sheet.RUBRIC_VERSION in text


def test_sheet_hides_everything_but_the_song_name(tmp_path):
    p = written_sheet(tmp_path, make_plays(tmp_path))
    txt = p.read_text(encoding="utf-8-sig").lower()
    for word in ("tier", "gate", "charter", "damaged chart is", "neversoft"):
        assert word not in txt.split("play_no")[1]  # data rows and header only
    assert "R12" in p.read_text(encoding="utf-8-sig")


def test_roundtrip_ingest(tmp_path, root):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c))
    s = ingest.ingest(p, root=root)
    assert s["n_rated"] == 20 and s["unrated"] == []
    out = list(csv.DictReader((root / "r12" / "r12-ratings.csv").open(encoding="utf-8")))
    assert [r["code"] for r in out] == [f"R{n:02d}" for n in range(1, 21)]
    assert out[0]["sync"] == "4" and out[0]["rubric"] == sheet.RUBRIC_VERSION
    assert out[0]["familiarity"] == "heard it"
    assert "tier" not in out[0] and "damage" not in out[0]
    trust = list(csv.DictReader((root / "r12-trust.csv").open(encoding="utf-8")))
    ids = [r["id"] for r in trust]
    assert "Songs/s5" not in ids  # the damaged chart's song is not rated through the gate file
    assert ids.count("Songs/s4") == 1
    assert all(r["instrument"] == "drums" for r in trust)


def test_repeat_consistency_flags_two_or_more(tmp_path, root):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c, sync=1, trust="no") if c == "R19" else full(c, sync=4))
    s = ingest.ingest(p, root=root)
    rc = s["repeat_consistency"]
    assert rc["first"] == "R04" and rc["second"] == "R19"
    assert rc["flag_2_or_more"] == ["sync"]
    trust = {r["id"]: r["trust"] for r in csv.DictReader((root / "r12-trust.csv").open(encoding="utf-8"))}
    assert trust["Songs/s4"] == "unsure"  # the two plays disagree


@pytest.mark.parametrize(
    "bad,msg",
    [
        ({"sync": 6}, "must be a whole number"),
        ({"sync": 3.5}, "must be a whole number"),
        ({"sync": "x"}, "not a number"),
        ({"trust": "maybe"}, "must be yes, no or unsure"),
        ({"familiarity": "no idea"}, "familiarity"),
        ({"playability": ""}, "4 of 5 scores"),
        ({"trust": ""}, "trust is empty"),
    ],
)
def test_ingest_rejects_bad_cells(tmp_path, root, bad, msg):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c, **bad) if c == "R03" else full(c))
    with pytest.raises(ingest.IngestError, match=msg):
        ingest.ingest(p, root=root)
    assert not (root / "r12" / "r12-ratings.csv").exists()  # nothing written on error


def test_ingest_requires_every_play_unless_partial(tmp_path, root):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: {} if c in ("R07", "R08") else full(c))
    with pytest.raises(ingest.IngestError, match="R07 is not rated"):
        ingest.ingest(p, root=root)
    s = ingest.ingest(p, root=root, allow_partial=True)
    assert s["unrated"] == ["R07", "R08"] and s["n_rated"] == 18


def test_ingest_never_invents_ratings(tmp_path, root):
    p = written_sheet(tmp_path, make_plays(tmp_path))  # blank sheet
    s = ingest.ingest(p, root=root, allow_partial=True)
    assert s["n_rated"] == 0 and len(s["unrated"]) == 20
    rows = list(csv.DictReader((root / "r12" / "r12-ratings.csv").open(encoding="utf-8")))
    assert rows == []


def test_ingest_unknown_code_and_duplicate(tmp_path, root):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c))
    with p.open("a", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerow(["21", "R99", "A", "B"])
        csv.writer(fh).writerow(["22", "R01", "A", "B"])
    with pytest.raises(ingest.IngestError) as e:
        ingest.ingest(p, root=root)
    assert "unknown code" in str(e.value) and "R01 appears twice" in str(e.value)


def test_ingest_accepts_excel_style_trailing_commas_and_cp1252(tmp_path, root):
    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c, worst_spot="2:10 caf\u00e9") if c == "R02" else full(c))
    raw = p.read_text(encoding="utf-8-sig")
    raw = "\n".join(line + (",,,,," if line.startswith(('"#', "#")) else "") for line in raw.splitlines())
    p.write_bytes(raw.encode("cp1252"))
    s = ingest.ingest(p, root=root)
    assert s["n_rated"] == 20
    rows = {r["code"]: r for r in csv.DictReader((root / "r12" / "r12-ratings.csv").open(encoding="utf-8"))}
    assert rows["R02"]["worst_spot"] == "2:10 caf\u00e9"


def test_gate_loader_reads_the_trust_file(tmp_path, root):
    from t2.gate.runner import load_ratings

    plays = make_plays(tmp_path)
    p = written_sheet(tmp_path, plays)
    fill(p, lambda c: full(c, trust="no") if c == "R01" else full(c))
    ingest.ingest(p, root=root)
    got = load_ratings(root)
    assert got[("Songs/s1", "drums")] == "no"
    assert ("Songs/s5", "drums") not in got


def test_cli_registers_ratings(capsys):
    from t2.cli import main

    with pytest.raises(SystemExit) as e:
        main(["ratings", "--help"])
    assert e.value.code == 0
    assert "ingest" in capsys.readouterr().out
