# Browser timing and first submission

Chrome measures the interval from the Submit click to the first animation frame containing the decision, next steps and expected amber alert. At each width, elements below the fold can still be rendered. The test uses fresh browser sessions, isolated SQLite files, local Chrome and OMP_NUM_THREADS=1. The earlier history-rendering trial used three fresh server launches per condition. Each launch covered all three supplied cases at 1440 × 900 and 390 × 844. The desktop Approve, narrow Decline and desktop Approve with verification cases took the first slot on successive launches. Pytest used a separate audit database, and the process was checked immediately before and after each timed submission.

The records cover Chrome 157.0.8103.79 and Python 3.11.9 on Windows. They use the same supplied case inputs and browser timer before and after the change. The earlier trial and its baseline have separate archive hashes in the [original raw evidence](browser_timing_profile.json).

## Release comparison

All **36 of 36** browser replays with Streamlit's source watcher disabled met the two-second target. The slowest was **0.412 s**. This comparison used the same three supplied cases, viewports, launch order and timing method as the automatic-watcher baseline. Each condition had three fresh server launches. The clean-extraction runs overlapped pytest, which had its own audit database. The experiment used the verified earlier ZIP with `STREAMLIT_SERVER_FILE_WATCHER_TYPE=none` as an override. The revised archive sets the same value in `.streamlit/config.toml`. Restart Streamlit after changing source files.

| Condition | Setting | Submission | n | Median s | Range s | Met ≤ 2 s |
|---|---|---|---:|---:|---|---:|
| Workspace | Automatic watcher | first | 3 | 1.912 | 0.278–2.228 | 2 |
| Workspace | Automatic watcher | later | 15 | 0.296 | 0.212–0.375 | 15 |
| Workspace | Automatic watcher | all | 18 | 0.303 | 0.212–2.228 | 17 |
| Workspace | Watcher disabled | first | 3 | 0.296 | 0.292–0.375 | 3 |
| Workspace | Watcher disabled | later | 15 | 0.278 | 0.179–0.329 | 15 |
| Workspace | Watcher disabled | all | 18 | 0.279 | 0.179–0.375 | 18 |
| Clean ZIP with pytest | Automatic watcher | first | 3 | 2.112 | 1.962–2.443 | 1 |
| Clean ZIP with pytest | Automatic watcher | later | 15 | 0.328 | 0.311–0.458 | 15 |
| Clean ZIP with pytest | Automatic watcher | all | 18 | 0.336 | 0.311–2.443 | 16 |
| Clean ZIP with pytest | Watcher disabled | first | 3 | 0.328 | 0.279–0.412 | 3 |
| Clean ZIP with pytest | Watcher disabled | later | 15 | 0.310 | 0.263–0.312 | 15 |
| Clean ZIP with pytest | Watcher disabled | all | 18 | 0.311 | 0.263–0.412 | 18 |

The median and range for server stages with the watcher disabled are in seconds. The LightGBM and SHAP intervals are included in scoring.

| Condition | Submission | n | Scoring s | LightGBM s | SHAP s | SQLite decision write s |
|---|---|---:|---|---|---|---|
| Workspace | first | 3 | 0.133 (0.132–0.193) | 0.010 (0.010–0.011) | 0.011 (0.010–0.014) | 0.018 (0.018–0.019) |
| Workspace | later | 15 | 0.118 (0.092–0.156) | 0.008 (0.005–0.011) | 0.012 (0.008–0.015) | 0.018 (0.016–0.023) |
| Clean ZIP with pytest | first | 3 | 0.157 (0.136–0.169) | 0.011 (0.009–0.014) | 0.014 (0.011–0.014) | 0.018 (0.016–0.109) |
| Clean ZIP with pytest | later | 15 | 0.132 (0.113–0.154) | 0.009 (0.007–0.010) | 0.011 (0.007–0.013) | 0.017 (0.016–0.031) |

In a fresh workspace launch with the automatic watcher, the first desktop Approve with verification result took 2.962 s. Scoring took 0.201 s, the SQLite decision write took 0.018 s, and the audit finished at 0.236 s after Submit. The app queued Next steps at 0.258 s. Streamlit sent that message at 2.949 s, and Chrome received it just before the result rendered. A separate automatic-watcher probe missed the five-second browser assertion. A server stack taken while waiting showed `LocalSourcesWatcher.update_watched_modules` running on Streamlit's event loop. That timed-out probe has no completed browser duration. Other probe runs showed long watcher scans after the result had rendered, consistent with the intermittent slowdown.

All decisions, probabilities within 1e-12, and verification flags matched. The [watcher validation data](browser_watcher_validation.json) contains individual observations and the sanitized stack excerpt. The [human pilot](user_timing.md) awaits participants.

## Earlier history-rendering experiment

| Condition | Version | Submission | n | Median s | Range s | Met ≤ 2 s |
|---|---|---|---:|---:|---|---:|
| Workspace | Before | first | 3 | 1.912 | 0.278–2.228 | 2 |
| Workspace | Before | later | 15 | 0.296 | 0.212–0.375 | 15 |
| Workspace | Before | all | 18 | 0.303 | 0.212–2.228 | 17 |
| Clean ZIP with pytest | Before | first | 3 | 2.112 | 1.962–2.443 | 1 |
| Clean ZIP with pytest | Before | later | 15 | 0.328 | 0.311–0.458 | 15 |
| Clean ZIP with pytest | Before | all | 18 | 0.336 | 0.311–2.443 | 16 |
| Workspace | After | first | 3 | 1.929 | 0.212–2.295 | 2 |
| Workspace | After | later | 15 | 0.279 | 0.198–0.348 | 15 |
| Workspace | After | all | 18 | 0.285 | 0.198–2.295 | 17 |
| Clean ZIP with pytest | After | first | 3 | 2.244 | 0.341–3.393 | 1 |
| Clean ZIP with pytest | After | later | 15 | 0.349 | 0.227–0.524 | 15 |
| Clean ZIP with pytest | After | all | 18 | 0.367 | 0.227–3.393 | 16 |

## Server timings

The table gives medians and ranges in seconds. Scoring includes fitted preprocessing, LightGBM probability, SHAP and the decision record. Time for LightGBM and SHAP is included in scoring. The SQLite interval includes masked audit serialization and commit.

| Condition | Version | Submission | n | Scoring s | LightGBM s | SHAP s | SQLite decision write s |
|---|---|---|---:|---|---|---|---|
| Workspace | Before | first | 3 | 0.188 (0.136–0.188) | 0.013 (0.009–0.017) | 0.020 (0.013–0.020) | 0.024 (0.021–0.024) |
| Workspace | Before | later | 15 | 0.124 (0.114–0.171) | 0.009 (0.004–0.011) | 0.012 (0.008–0.019) | 0.025 (0.020–0.030) |
| Clean ZIP with pytest | Before | first | 3 | 0.155 (0.130–0.177) | 0.011 (0.010–0.012) | 0.013 (0.012–0.014) | 0.018 (0.018–0.057) |
| Clean ZIP with pytest | Before | later | 15 | 0.146 (0.131–0.232) | 0.009 (0.007–0.014) | 0.012 (0.009–0.021) | 0.022 (0.020–0.056) |
| Workspace | After | first | 3 | 0.159 (0.142–0.186) | 0.013 (0.010–0.013) | 0.012 (0.010–0.018) | 0.024 (0.022–0.030) |
| Workspace | After | later | 15 | 0.145 (0.112–0.183) | 0.010 (0.008–0.013) | 0.013 (0.008–0.015) | 0.024 (0.020–0.035) |
| Clean ZIP with pytest | After | first | 3 | 0.194 (0.193–0.256) | 0.014 (0.010–0.017) | 0.016 (0.015–0.025) | 0.023 (0.022–0.023) |
| Clean ZIP with pytest | After | later | 15 | 0.170 (0.148–0.253) | 0.011 (0.009–0.018) | 0.016 (0.010–0.021) | 0.025 (0.022–0.061) |

## Slow observations

| Run | Launch | Case | Viewport | Submit to result s | Scoring s | SQLite s |
|---|---:|---|---|---:|---:|---:|
| Earlier concurrent smoke | 1 | Approve | 1440 × 900 | 2.330 | — | — |
| Previous final ZIP smoke | 1 | Approve | 1440 × 900 | 2.643 | — | — |
| Automatic watcher transport trace | 3 | Approve with verification | 1440 × 900 | 2.962 | 0.201 | 0.018 |
| Earlier workspace repeat | 1 | Approve | 1440 × 900 | 2.178 | — | — |
| Earlier clean ZIP repeat with pytest | 1 | Approve | 1440 × 900 | 2.743 | — | — |
| Before · Workspace | 3 | Approve with verification | 1440 × 900 | 2.228 | 0.188 | 0.024 |
| Before · Clean ZIP with pytest | 1 | Approve | 1440 × 900 | 2.443 | 0.177 | 0.057 |
| Before · Clean ZIP with pytest | 3 | Approve with verification | 1440 × 900 | 2.112 | 0.155 | 0.018 |
| After · Workspace | 2 | Decline | 390 × 844 | 2.295 | 0.186 | 0.022 |
| After · Clean ZIP with pytest | 2 | Decline | 390 × 844 | 2.244 | 0.194 | 0.023 |
| After · Clean ZIP with pytest | 3 | Approve with verification | 1440 × 900 | 3.393 | 0.193 | 0.022 |
| Before · handoff trace · Workspace | 1 | Approve | 1440 × 900 | 3.193 | 0.168 | 0.026 |
| Before · handoff trace · Clean ZIP with pytest | 1 | Approve | 1440 × 900 | 2.578 | 0.193 | 0.025 |

The [earlier standard checks](browser_verification.json) were 30/30 within two seconds. The [earlier six-run repeats](browser_timing_repeat.json) each went 5/6. The two focused handoff traces are listed separately from the 36-run before sample. In those traces, scoring began within 22 ms of clicking Submit and SQLite finished by 235 ms. The browser result appeared at 3.193 s in the workspace and 2.578 s in the clean extraction with pytest. Both traces showed a gap in delivered WebSocket frames before the result. The measurements locate most of the delay after the audit write. A second focused probe instrumented Streamlit’s result enqueue with the trial rendering. All four probe replays were fast at 0.233–0.268 s. Streamlit queued Next steps within 0.243 s on those replays. The later watcher investigation above followed up on this delivery gap.

The trial deferred building the closed question history until it was opened. Both versions passed 33 of 36, and the trial raised first-submit medians in both conditions. The trial was reverted.

## Repeat the comparison

In PowerShell at the project root, install Playwright into a temporary import path and point the runner at a matching release ZIP. Keep `manifest.json` and the ZIP checksum beside the archive. Use a new output filename for each run.

```powershell
$abcProbeTools = Join-Path $env:TEMP 'abc-probe-tools'
& '.\.venv\Scripts\python.exe' -m pip install --target $abcProbeTools playwright
$abcPriorPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $abcProbeTools
    & '.\.venv\Scripts\python.exe' -B src/profile_submission_latency.py --archive submission/ABC_Credit_Submission.zip --output (Join-Path $env:TEMP 'abc-browser-profile.json')
} finally {
    $env:PYTHONPATH = $abcPriorPythonPath
}
```

Use `--chrome` if Chrome is installed elsewhere. Add `--launches 1 --limit 2 --trace-browser` for the focused timing trace.

To reproduce the original configuration for comparison, set `$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "auto"` before running the command. Clear that override for the revised release setting. The trace option reports Streamlit queue, delivery and module scanning intervals.
