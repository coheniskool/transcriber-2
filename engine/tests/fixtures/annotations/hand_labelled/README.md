# Tier C — hand-labelled solo-piano excerpts

**Fourteen excerpts, labelled by a human on 2026-09-17** — from published
chord sources timed against the audio, not purely by ear. See *Where the
chords came from* before trusting any one song. Until then this tier was
deliberately empty, and the reason below still governs every file here.

T51's own acceptance criteria say what belongs here: 10–15 short solo-piano
excerpts, each with a Harte `.lab` chord file a human actually listened to
and checked. That is the whole point of this tier — it is the only ground
truth in the harness that a corpus does not merely *assert*, and it is what
T55's reliability diagram is built on: correlating the confidence flag
against *known* errors, not against another algorithm's opinion.

Nothing in this codebase can listen to music. Generating plausible-looking
`.lab` files here — from the pipeline's own chord detection, for instance —
would not create ground truth; it would create a mirror that validates
nothing, and T55 would end up measuring agreement with itself while
believing it had measured correctness.

## Where the chords came from

No file here came from the pipeline. Chord names came from a published
source; the chord *changes* were timed by a human against the audio. What
that source was matters, because none of these covers is guaranteed to
follow it bar for bar.

| Song | Excerpts | Chord source | Adjustment |
|---|---|---|---|
| Coming Up Roses | `000s` `024s` `030s` `075s` `120s` `165s` | **Cropped from `coming_up_roses_full.lab`** (2026-10-05); that file came from a capo-3 chord chart, tapped against the audio in `tools/chord_labeller.html` | Transposed to sounding pitch by the tool. |
| The Gambler (fun.) | `030s` `075s` `120s` `165s` | **Cropped from `gambler_full.lab`** (2026-10-05); that file came from a chord chart already in B-flat, tapped against the audio in the labeller | None needed. |
| Elephant Gun (Beirut) | `030s` `075s` `120s` `140s` | Ultimate Guitar chords, <https://tabs.ultimate-guitar.com/tab/beirut/elephant-gun-chords-620733> | Tab is written for **capo 6**; roots transposed **+6** semitones to sounding pitch. Not yet labelled in full. |

**The Roses and Gambler excerpt labels were replaced.** They were first
labelled one excerpt at a time — Roses from sheet music and a MIDI piano-roll
video (<https://www.youtube.com/watch?v=honv0eqpkfw>) whose intro was
corrected by a guessed 6 s, The Gambler from a guitar tab
(<https://tabs.ultimate-guitar.com/tab/fun-/the-gambler-chords-1210018>,
capo 3, transposed +3). When the whole songs were later labelled directly
against the audio, the two sets disagreed: Roses excerpts matched the
whole-song roots on 0.00–0.71 of their time, with a different best time
shift for each (-3 s to +5.3 s), so no single intro offset could repair them.
The whole-song labels were timed against the file itself with the audio
delay set, so each excerpt is now the matching 15 s crop of them, with
every start verified (cross-correlation, 0.992–1.000) to sit exactly where
its filename says. The earlier per-excerpt labels remain in git history
(commit `5d5eb14`).

Elephant Gun's tab labels were first committed as chord *shapes*. That was
found from the scores, not by reading the pipeline's chords: shifting each
song's labels by every semitone, Elephant Gun scored root WCSR 0.373 at +6
against 0.000 unshifted, where labels scored against a *different* song's
audio reach 0.22–0.28 at their best shift. The tab page then independently
gave that capo, and The Gambler's +3 was found and confirmed the same way.

**Caveats.** Elephant Gun's tab describes the original recording, and the
audio is a solo-piano cover; where a cover rearranges or reharmonises, the
label is wrong and the pipeline is not. It is the weakest song on that
account — +6 is only modestly above chance, and `elephant_gun_140s` still
scores 0.000 after the transposition. Excerpts `coming_up_roses_000s` and
`024s` were added beyond the original twelve, cut from the local audio at
0 s and 24 s.

## Twelve excerpts are cut and waiting to be labelled (2026-09-16)

The audio step is done. Twelve 15-second mono excerpts — four each from the
three local solo-piano covers ("The Gambler", "Elephant Gun", "Coming Up
Roses") — are in

```
~/.cache/piano-transcriber/hand-labelled-audio/
    gambler_030s.wav  gambler_075s.wav  gambler_120s.wav  gambler_165s.wav
    elephant_gun_030s.wav  elephant_gun_075s.wav  elephant_gun_120s.wav  elephant_gun_140s.wav
    coming_up_roses_030s.wav  ...
```

Point `HAND_LABELLED_AUDIO_HOME` at that folder. Each file's name is the stem
the loader matches, so labelling `gambler_030s.wav` means writing
`gambler_030s.lab` **here**, next to this README, and nothing else changes.

No `.lab` files were written as stubs on purpose: `load_tier_c` parses every
`.lab` it finds, so an empty one would break the loader for everyone, and a
generated one would be the mirror this file warns about.

## Whole songs (2026-09-17, two labelled 2026-09-18/19)

Beside the fourteen excerpts, all three covers are now in
`HAND_LABELLED_AUDIO_HOME` complete, so a song can be labelled end to end
rather than in fifteen-second windows:

| Stem | Length | Labels |
|---|---|---|
| `gambler_full` | 4:12 | **253 chords**, labelled 2026-09-18 |
| `coming_up_roses_full` | 3:39 | **53 chords**, labelled 2026-09-19 |
| `elephant_gun_full` | 2:48 | none yet |

Their times run from 0 at the start of the song, not of an excerpt. The
excerpt fixtures stay: they are what the earlier numbers were measured on,
and a whole-song set is only comparable once it exists.

Both were labelled in `tools/chord_labeller.html` by tapping each chord
change against the audio, with the chord names taken from a pasted chord
chart — The Gambler from a chart already written in B-flat (no capo),
Coming Up Roses from one written for **capo 3** and transposed to sounding
pitch by the tool. The charts themselves are kept with the labels in the
tool's own store.

The two sets are at very different grain, which matters when reading their
scores: The Gambler averages a chord every 0.61 s and follows the
`Bb - Bb/A - Gm - F` walk-downs through the bar, while Coming Up Roses
averages 4.62 s, about one chord per bar. Every boundary is a chance to be a
beat out, so the denser set is the harder test by construction.

Checked on import: all 306 labels validate and encode in `mir_eval`, each
file covers its audio exactly from 0.0 to the recording's own duration with
no gaps, overlaps or segments under 50 ms, and the no-chord spans agree with
the measured audio — the room tone in The Gambler was marked `N` to 10.372 s
where the music actually begins at 10.40 s.

## Adding a fixture

`tools/chord_labeller.html` (open it in a browser) is the easiest way to do
steps 2-3: load the excerpt, paste the tab or chord chart and its capo, tap
each chord change while it plays, then fix boundaries and download a
validated `.lab`. It never detects chords or boundaries itself, so nothing it
writes can come from the pipeline.

1. Pick an 8–20 second solo-piano excerpt. It does not need to be
   copyright-free — only the `.lab` file is committed, never the audio.
2. Listen and write down the chords by ear, in
   [Harte notation](https://ismir2005.ismir.net/proceedings/1080.pdf)
   (`C:maj`, `A:min7`, `N` for no chord), with onset/offset times in seconds.
   `mir_eval.io.load_labeled_intervals` is what reads it back — check the
   file parses with that before committing it.
3. Name the file after the excerpt (`some_song_bars_1-8.lab`) and drop it in
   this directory. `load_tier_c()` in `../../../src/piano_transcriber/eval/fixtures.py`
   picks up every `.lab` file here automatically — nothing else needs to
   change.
4. Put the matching audio locally, named identically with an audio
   extension (`some_song_bars_1-8.wav`), under whatever directory
   `HAND_LABELLED_AUDIO_HOME` points at. Never commit it.

Beats or a key signature can go in the same fixture once `load_tier_c` grows
support for them; chords are what the loader reads today.
