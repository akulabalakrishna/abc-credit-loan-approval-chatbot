# Examiner review: current status

Source of truth: [submission/final_audit.json](../submission/final_audit.json), [verification_current.json](verification_current.json) and [scenarios.json](scenarios.json). The website uses the frozen full-data fit (model version 1.2.0) with a binary threshold of 0.07 and a separate affordability flag.

| Item | Status | Evidence |
|---|---|---|
| Tests | 103 passed (historical release baseline) | `pytest -q`; clean-extraction result in submission_verification.json |
| Three supplied scenarios | Approve 0.018585, Decline 0.176542, Approve with verification 0.044492 | scenarios.json, verification_current.json |
| Browser latency (Y = 2 s) | 36/36 replays under 2 s with the watcher disabled; final smoke median 262.5 ms (6/6) | browser_timing_method.md, final_audit.json |
| Masked demo recording | Done: `submission/demo.webm`, 53.6 s, SHA-256 verified | demo_video_verification.json |
| Accuracy benchmark and precision trade-off | Done from saved predictions | accuracy_benchmark.md, precision_tradeoff.md |
| Human timing (X = 120 s, Y = 2 s) | **Pending**: n = 0 participants; 102 s is an estimate | user_timing.md, user_timing_checklist.md |
| Official hold-out predictions | **Pending**: examiner file and output format not supplied; pipeline validated on a label-free sample | prediction_validation.md |
| Live viva | **Pending** | viva_practice.md |
