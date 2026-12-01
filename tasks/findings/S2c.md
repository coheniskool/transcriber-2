# S2c: `.mid` meta, vocals and sections

Module `engine/t2/charts/midi_meta.py`, `read_midi_meta(path) -> Chart` (format `mid`). Tests: `engine/tests/unit/test_charts_midi_meta.py` (fixtures built with mido, one per event type).

- Tempo and time signatures: every `set_tempo` and `time_signature` on any track, with tick and seconds; `TempoMap.resolution` is the file's ticks per beat. No default tempo or signature is invented when absent (`seconds_at` still assumes 120 BPM, per T8a). Note mido's `denominator` is the real value (8), not the MIDI power-of-two byte.
- Sections: `[section X]` and `[prc_X]` in EVENTS; name is the text after the prefix (`verse_1`); each ends at the next one.
- Text events: other EVENTS text and tempo-track text/markers go to `Chart.events`; bracketed text in a vocal track goes to `Track.text_events`. All verbatim.
- Vocals: `PART VOCALS` -> `vocals`, `HARM1..3` (also `PART HARM1..3`) -> `harm1..3`. Pitched notes 36-84 become Notes; 96/97 percussion become pitchless Notes (pitch None, flag PITCHLESS); 105/106 -> PHRASE; 116 -> STAR_POWER. Lyrics kept verbatim with `end` = their note's end; trailing `+` flags SLIDE, `#`/`^` flags PITCHLESS.
- HARM2/HARM3 lyrics are not inherited from HARM1 (lossless rule); consumers decide.

Not done: range-shift notes 0-35 ignored; no real-song check (S2d does that); notes 105 vs 106 are not distinguished in the span.
Env note: the worktree has no venv; tests ran with the main checkout's `engine/.venv` and `PYTHONPATH=.` from `engine/`.
