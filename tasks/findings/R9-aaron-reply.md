# R9 Aaron's reply (parts B, C and D recorded 2026-12-05; R9 complete)

Source: relayed by the boss session from Aaron. Replies to `tasks/findings/R9-aaron-request.md`.

## Part B
- **B1 Kit:** a regular 4-lane kit (four pads, kick pedal), no cymbal pads, so **not pro drums**. R12's kit-mapping anchor must not ask him to judge cymbal-vs-tom lanes.
- **B2 Double kick:** 2x kick **off**.
- **B3 Time of day:** **daytime only**, out of respect for neighbours. R12's sheet says so; no other time limit.

## Kept set: 38 songs (codes hidden from tier)
All 38 pass the R9 pool filter. The STRUM-training rule was kept, by Aaron's choice. Tier 1 count is at least 9, so R12's need for 7 holds. Query scripts are in the boss's scratchpad (`task12.py`, `task3.py`); not in the repo.

**From the C list (25 songs; C03, C06, C17, C25 and C27 dropped):**
- C01: The Dandy Warhols - Bohemian Like You
- C02: Coldplay - The Nappies (I Am Your Baby's Daddy)
- C04: The White Stripes - Blue Orchid
- C05: Kirby Krackle - Vault 101
- C07: Foxy Shazam - I Like It
- C08: Citizen Cope - I Couldn't Explain Why
- C09: Tiffany - I Think We're Alone Now (2019)
- C10: ABBA - Gimme! Gimme! Gimme! (A Man After Midnight)
- C11: Michael Jackson - Remember the Time
- C12: Sum 41 - Handle This
- C13: Oasis - I'm Outta Time
- C14: Yeah Yeah Yeahs - Dull Life
- C15: The Slip - Children of December
- C16: Aerosmith - Love in an Elevator
- C18: Midnight Riders - One Bad Man
- C19: Macy Gray - I Try
- C20: Eagles - Life In The Fast Lane
- C21: George Michael - Careless Bees
- C22: Paramore - The Only Exception
- C23: MJ Kroll - Believe
- C24: C&O - Wings of Infinity
- C26: Maroon 5 - She Will Be Loved
- C28: Christina Marie Magenta - Flags
- C29: Look Left - Top
- C30: Bruce Springsteen - I'm on Fire

**From his played-and-qualifying list (5 songs):**
- Third Eye Blind - Semi-Charmed Life '09
- Smash Mouth - Can't Get Enough of You Baby
- Good Kid - Tell Me You Know
- Eiffel 65 - Blue (Da Ba Dee)
- A Flock of Seagulls - I Ran (So Far Away)

**Played-artist songs under 4 minutes (8 songs):**
- Weezer - December
- Weezer - Memories
- Good Kid - Osmosis
- Good Kid - Wall
- My Chemical Romance - Demolition Lovers
- OK Go - White Knuckles
- Queen - C-lebrity
- Two Door Cinema Club - Can Talk

## Selection bias (record in R12 and R13)
13 of the 38 (the 5 + 8 above) were chosen by Aaron for familiarity, not drawn at random. Familiar songs are likely better charted, so this is a selection bias. R12 keeps the seeded selection (damaged charts and the repeat) over the 38, fixes the code order before selecting, and ratings stay blind to the charter.

## Part C
Aaron's answer: **"youtube ok all 8"**. He owns no release files, so R14 pulls the official uploads for all 8 rows through the existing YouTube path (T14). Constraints (boss, 2026-12-05): YouTube uploads may be a different master or edit, so R14's length and alignment checks decide which rows count (AC9 still needs at least 5 to pass); the Dire Straits row (row 5) must match the 5:41 chart cut; official channel uploads only; note each URL and its length in the findings; keep the audio on F: and never commit it.

## Part D (R18 tab/MIDI files)
The originals do not work: Wolfmother - Back Round has only a `song` stem, and No Doubt - Bathwater has no bass stem. Paid Guitar Pro sources were ruled out by Aaron. Replacement files were downloaded with Aaron's approval from bitmidi.com, kept on F: only, never committed:
- **D1, tempo drift:** `F:	ranscriber-2\inputs18-tabs\Led Zeppelin - Black Dog.mid`. Type 1, 384 tpq, one tempo (150 BPM), 38 time-signature changes (4/4, 2/4, 5/4). Tracks: Drums (ch10, 1032 notes), Bass (651), Guitar 1 and Guitar 2 (overdriven), and a "Vocal" track using the Distortion Guitar program (a track-picking decoy). The library chart has drums, guitar and bass stems.
- **D3, full band and track picking:** `F:	ranscriber-2\inputs18-tabs\Led Zeppelin - Gallows Pole.mid`. Type 1, 120 tpq, 84 BPM, 4/4 with 2/4 bars. Tracks: drums, bass (finger), two steel acoustic guitars, plus mandolin, banjo, a fiddle and a voice track using Bagpipe and Pad programs as decoys. Library stems: drums, guitar, bass.
- **D2, repeat signs:** no free source exists and MIDI cannot carry repeats. **Untested gap** in R18: covered only by the synthetic tests, and must not be claimed as tested on real files.
- Both MIDIs are fan transcriptions on a fixed grid, so their accuracy is unknown: R18 judges alignment, not note accuracy against them.

