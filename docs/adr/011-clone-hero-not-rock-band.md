# ADR-011: The chart writer targets Clone Hero, not Rock Band, where the two differ

Status: **Proposed** (T17a, Opus 5.5, 2026-12-14). Builds on SPEC-chart-style 4.2.6 ("Clone Hero's behaviour
decides the output") and Aaron's Checkpoint 2.5 answers (decisions.md 2026-12-14: C01 b, C02 b, C03, C07, C08, C09,
C11 as recommended). Code: `engine/t2/charts/builder.py` (interface), `engine/t2/charts/guitar.py` (policy).

## Context

Most of our style evidence is Rock Band's: the C3 authoring docs and Harmonix charts are most of Tier 1. The output
plays in Clone Hero, which reads the same `.mid` with different rules in a few places. Where they differ, a chart
written to Rock Band's rule can play differently in Clone Hero (a HOPO turns into a strum, a tail disappears).

## Decision

Where Clone Hero and Rock Band differ, the writer encodes for Clone Hero and keeps Rock Band's style only where
Clone Hero plays it the same.

| Topic | Rock Band (C3) | Clone Hero | Writer does |
|---|---|---|---|
| Natural HOPO | different colours within a 1/16 note (`fact.rb.hopo_threshold`) | `.mid`: floor(res/3)+1 ticks, chords and repeated notes never (`fact.ch.hopo_threshold_mid`); song.ini `hopo_frequency` / `eighthnote_hopo` change it (`fact.ch.hopo_ini_override`) | resolves HOPOs with Clone Hero's rule and **always writes `hopo_frequency`**, so a game with another default reads the same HOPOs; no forced HOPOs (C09) |
| Sustain cutoff | any note over a 1/16 note gets a tail (`fact.rb.sustain_cutoff`) | `.mid` drops tails at or under res/3+1 ticks (`fact.ch.sustain_cutoff_mid`) | tails start at 3/8 beat (measured, C03); short notes written 1/64 note long, under the cutoff |
| Sustain gap | 1/32 note minimum, 1/16 standard | scan-chart flags under 40 ms | max(1/32 note, 40 ms) (C07); 1/16 stays an info hint |
| Chord lengths, overlap | one length per chord, no overlap | extended sustains and disjoint chords play (`fact.ch.extended_sustains`) | Rock Band's: one length, no overlap (C08); Clone Hero's extended sustains are a later style option |
| Medium/Easy lanes | every Expert lane on every difficulty (RB3) | scan-chart flags orange on Medium, orange/blue on Easy | guitar and bass: scan-chart's (C01 b). Keys excluded (C10): C3's keys page, every colour on every difficulty. For T18 |
| Medium/Easy forcing, Easy chords | no forced HOPOs, no Easy chords | allowed | C3's (C09, C11): they cost nothing in Clone Hero; for T18 |
| Song timing | `delay` / audio offset common | tick 0 = audio 0 with `delay` 0 works everywhere | a one-beat lead-in tempo puts the first detected beat on a whole beat; `delay` stays 0 |
| Pro drums, star power note | implied by the track | needs `pro_drums` and `multiplier_note = 116` in song.ini | T17c writes them; drums builder (T17d) states `drum_type` |

## Consequences

- Every generated chart states the settings it was written for: `Track.settings` (`hopo_threshold_ticks`,
  `sustain_cutoff_ticks`) and `ChartSettings.ini_fields()` for song.ini. `midi_write` then adds no forcing marker.
- Rock Band lint rules that Clone Hero plays differently (`fact.rb.*`) are never errors on generated charts.
- The lead-in beat can be very fast when the first detected beat is close to audio 0 (Wolfmother: 895 BPM for
  67 ms). Clone Hero and scan-chart accept it; a charter may find it odd in Moonscraper.
- Not decided here: Guitar Hero (Neversoft) style options (extended sustains, orange on Medium) stay off until
  Aaron asks for them.
