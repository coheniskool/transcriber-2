"""S1: tier rules, exclusions, dedupe, artist cap and AC-S11 (cap and split integrity)."""

from __future__ import annotations

import random

from t2.style import index as sx

CFG = sx.load_tiers()


def rec(i, artist="a", title=None, charter="", icon="", **kw):
    key = f"{artist.lower()}|{(title or f't{i}').lower()}"
    return {
        "id": f"Songs/{artist} - {title or f't{i}'}/{i}", "artist": artist, "title": title or f"t{i}",
        "charter": charter, "icon": icon, "song_key": key, "artist_key": artist.lower(),
        "artist_parts": [artist.lower()], "stems": ["song"], "dup": False, "needs_review": False,
        "match_status": "pass", "match_pass": True, "has_separate_stems": True,
        "diffs_guitar": "EMHX", **kw,
    }  # fmt: skip


def test_colour_tags_and_case_normalised():
    assert sx.classify(rec(1, charter="<color=#fff>Neversoft</color>"), CFG)[0] == 1
    assert sx.classify(rec(1, charter="HARMONIX"), CFG)[0] == 1


def test_tier_rules():
    assert sx.classify(rec(1, icon="rb3dlc"), CFG)[0] == 1
    assert sx.classify(rec(1, icon="rbn"), CFG)[0] == 2
    assert sx.classify(rec(1, charter="c3"), CFG)[0] == 2
    assert sx.classify(rec(1, charter="someone"), CFG)[0] == 3
    tier, tags, why = sx.classify(rec(1, charter="capta1n_guitarhero, harmonix"), CFG)
    assert (tier, tags, why) == (2, ["edited-official"], "")


def test_exclusions():
    assert sx.classify(rec(1, charter="harmonix", icon="fortnite"), CFG)[2] == "fortnite"
    assert sx.classify(rec(1, charter="festival"), CFG)[2] == "fortnite"
    assert sx.classify(rec(1, title="Live at Pop Festival"), CFG)[2] == ""
    assert sx.classify(rec(1, icon="ghtv"), CFG)[2] == "ghl"
    assert sx.classify(rec(1, charter="strum"), CFG)[2] == "strum-output"
    assert sx.classify(rec(1, charter="alt-strumproductions"), CFG)[2] == ""
    assert sx.classify(rec(1, dup=True), CFG)[2] == "dup"
    assert sx.classify(rec(1, match_status="fail"), CFG)[2] == "audio-match-fail"
    assert sx.classify(rec(1, match_status="unchecked"), CFG)[2] == ""


def test_dedupe_versions_and_counts():
    recs = [
        rec(1, "x", "song", icon="rbn", diffs_guitar="X"),
        rec(2, "x", "song", charter="harmonix", diffs_guitar="EMHX"),
        rec(3, "y", "other", icon="rbn", diffs_guitar="HX", diffs_drums="EX"),
    ]
    res = sx.build_gold(recs, CFG)
    kept = [s for s in res["songs"] if s["in_gold"]]
    assert len(kept) == 2
    best = next(s for s in kept if s["artist"] == "x")
    assert best["tier"] == 1 and best["n_versions"] == 2
    assert any(e["reason"] == "duplicate-version" for e in res["excluded"])
    grid = res["counts"]["tier_instrument_difficulty"]
    assert grid["tier1"]["guitar"] == {"E": 1, "M": 1, "H": 1, "X": 1}
    assert grid["tier2"]["drums"] == {"E": 1, "X": 1}


def test_ac_s11_cap_and_splits():
    """No artist above the cap in the gold set; no song (any version) in two splits."""
    rng = random.Random(7)
    recs = []
    n = 0
    for a in range(40):
        for s in range(rng.randint(1, 25)):
            for v in range(rng.randint(1, 3)):  # several versions per song
                n += 1
                recs.append(rec(n, f"artist{a}", f"song{s}", icon=rng.choice(["rbn", "rb3dlc"])))
    # collaborations must stay together and count toward both artists
    for k in range(30):
        n += 1
        r = rec(n, "artist1 & artist2", f"collab{k}", icon="rbn")
        r["artist_parts"] = ["artist1", "artist2"]
        recs.append(r)
    res = sx.build_gold(recs, CFG)
    kept = [s for s in res["songs"] if s["in_gold"]]
    cap = CFG["gold"]["cap_per_artist"]
    assert kept
    assert sx.check_gold(kept, cap) == []
    assert any(e["reason"] == "artist-cap" for e in res["excluded"])
    # the cap really binds: a tampered set is caught
    over = [dict(s, artist_parts=["z"]) for s in kept[: cap + 1]]
    assert sx.check_gold(over, cap)
    split_of: dict[str, set[str]] = {}
    for s in kept:
        for vid in s["version_ids"]:
            split_of.setdefault(s["song_key"], set()).add(res["split"]["folder_split"][vid])
    assert all(len(v) == 1 for v in split_of.values())


def test_deterministic():
    recs = [rec(i, "same", f"s{i}", icon="rbn") for i in range(30)]
    a = {s["id"] for s in sx.build_gold(recs, CFG)["songs"] if s["in_gold"]}
    b = {s["id"] for s in sx.build_gold(list(reversed(recs)), CFG)["songs"] if s["in_gold"]}
    assert a == b and len(a) == CFG["gold"]["cap_per_artist"]
