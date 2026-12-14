# Human completion timing

**Current sample**

| Interval | Completed observations | Median | Range | Met target |
|---|---:|---|---|---|
| Greeting through decision and next steps (X = 120 s) | 0 | Pending | Pending | Pending |
| Submit through visible result (Y = 2 s) | 0 | Pending | Pending | Pending |

The **102-second estimate** allows 52 seconds for the predictive questions, 20 for affordability and 30 for overhead. See the [automated browser timings](browser_timing_method.md). For running the sessions, use the [one-page checklist](user_timing_checklist.md).

## Capture one observation

Use a fresh browser session for each first-time participant. Privately provide answers from the supplied case card and explain that the vehicle price and down payment were reconstructed from source loan amount and LTV. Let the participant drive the site. Keep contact fields empty and keep the console with the case card off any shared screen.

1. Start the chatbot as described in the [README](../README.md). Leave that PowerShell window open.
2. In another PowerShell window at the project root, create a private timing environment with Chrome available on this computer. This setup is only needed for the optional timing tool.

```powershell
$abcTimingEnv = Join-Path $env:TEMP 'abc-timing-env'
& '.\.venv\Scripts\python.exe' -m venv $abcTimingEnv
$abcTimingPython = Join-Path $abcTimingEnv 'Scripts\python.exe'
& $abcTimingPython -m pip install playwright pandas
```

3. Aim for five first-time participants and include at least one narrow-screen session. Use a new anonymous alias and output filename for each participant. Add `--narrow` for the 390 × 844 viewport. The `--case` options are `approve`, `decline` and `approve_with_verification`.

```powershell
& $abcTimingPython -B src/time_human_session.py --participant P01 --case approve --output (Join-Path $env:TEMP 'abc-timing-P01.json')
```

4. Hand control to the participant when the timing tool covers the greeting with its start button. The participant clicks **Start reading the application**, completes the application and clicks **Finished reading the decision and next steps** after reading the result. Include answer entry, clarification, summary edits and submission. The browser separately measures the Submit click to the first rendered frame with the decision text, next steps and any expected verification alert. An unexpected result or an abandoned application yields no completed observation. Log any assistance or interruptions alongside the anonymous observation.
5. Include only measured human intervals in each calculation. Report sample count, individual times, median and range for each interval. An incomplete attempt can contribute a submit duration if that interval was captured. Compare total time with **X = 120 seconds** and Submit-to-result time with **Y = 2 seconds**. Record how many observations met each target. Keep automated calibration and the masked demo out of the human sample.

Only the anonymous alias, case alias, viewport and two durations are saved. Keep timing JSON in the private temporary folder until the aggregate can be reported.

The timing controls were calibrated with automated replays of all three supplied cases. Those replays produced both expected intervals and are excluded from the human sample. If Chrome is installed in a different location, pass its executable path with `--chrome`.

For each anonymous record, log assistance and interruptions in a separate facilitator note. Use brief descriptions without names or applicant values.

## Facilitator record

Use this planned sequence to cover each case and include narrow-screen sessions. The status column records the current state. Replace it with Completed or Incomplete after each attempt. For an incomplete session, record where it stopped and any timing captured. Report the number of attempts, completed sessions and incomplete sessions separately, with a completion count for each interval.

| Planned alias | Supplied case | Viewport | Status | Total s | Submit to result s | Assistance, interruption or stopping point |
|---|---|---|---|---:|---:|---|
| P01 | Approve | 1440 × 900 | Awaiting participant | | | |
| P02 | Decline | 1440 × 900 | Awaiting participant | | | |
| P03 | Approve with verification | 390 × 844 | Awaiting participant | | | |
| P04 | Approve | 390 × 844 | Awaiting participant | | | |
| P05 | Approve with verification | 1440 × 900 | Awaiting participant | | | |

Say “Use the supplied case card to complete the application. Read the decision and next steps before pressing Finished.” Let the participant choose the actions and enter the answers. Write “None” for assistance or interruptions only after observing the session. Use inclusive limits when counting passes. Keep the individual results paired with their aliases, case, viewport and notes.
