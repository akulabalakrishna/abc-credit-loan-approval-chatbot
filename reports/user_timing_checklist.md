# Human timing pilot: one-page checklist (5 participants)

Status: **pending, n = 0**. Fill in only what you observe. Full protocol: [user_timing.md](user_timing.md). Targets: **X = 120 s** (greeting to decision and next steps read), **Y = 2 s** (Submit to visible result).

## Before the first participant (once)

- [ ] Window 1: start the chatbot (`README.md` command) and leave it open. Check http://127.0.0.1:8501 loads.
- [ ] Window 2: create the timing environment (step 2 of `user_timing.md`: `abc-timing-env` with `playwright pandas`).
- [ ] Print or prepare the three private case cards (Approve, Decline, Approve with verification). Keep them off any shared screen.
- [ ] Use a fresh audit database. Contact fields stay empty.

## For each participant (P01-P05)

- [ ] First-time user (has never seen the app). Record only the anonymous alias, never a name.
- [ ] Run (add `--narrow` for the 390 x 844 sessions):
  `& $abcTimingPython -B src/time_human_session.py --participant P0n --case <case> --output (Join-Path $env:TEMP 'abc-timing-P0n.json')`
- [ ] Read aloud: "Use the supplied case card to complete the application. Read the decision and next steps before pressing Finished."
- [ ] Hand over. Do not help unless asked; note any help or interruption below.
- [ ] Participant clicks **Start reading the application**, completes it, then clicks **Finished reading the decision and next steps**.
- [ ] Copy the two durations from the JSON into the table.

| Alias | Case | Viewport | Completed? | Total s (X <= 120?) | Submit to result s (Y <= 2?) | Help / interruption |
|---|---|---|---|---|---|---|
| P01 | Approve | 1440 x 900 | | | | |
| P02 | Decline | 1440 x 900 | | | | |
| P03 | Approve with verification | 390 x 844 | | | | |
| P04 | Approve | 390 x 844 | | | | |
| P05 | Approve with verification | 1440 x 900 | | | | |

## After the fifth participant

- [ ] Report n, each time, median and range for both intervals, and how many met X and Y (inclusive limits).
- [ ] Update the "Current sample" table in `user_timing.md`. Do not mix in automated replays or the demo video.
- [ ] Add one line to `decisions.md` with the result. If the median exceeds 120 s, say so and explain which question took longest.
- [ ] Delete the private timing JSON files from `%TEMP%` once the aggregate is recorded.
