"""Day 8: latency benchmark over 100 scored applications -> reports/latency.md (+ figure 24).

Three levels, each timed per single application (how the chatbot calls it):
* model-only  : the LightGBM estimator on an already-transformed row;
* pipeline    : saved Pipeline on the raw 6-field row (clean -> features -> model);
* end-to-end  : scorer.decide(answers) = policy rules + one transform + model + SHAP reasons + bands.
The model bundle is loaded and warmed up (10 calls) BEFORE timing; its load time is reported separately.

Run from the project root:  python src/benchmark.py
"""
from __future__ import annotations

import os
import platform
import sys
import time
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from clean import RANDOM_STATE, REPORTS  # noqa: E402
from eda import BASE, DECLINE, GREY, save, set_theme  # noqa: E402

N_APPS, WARMUP = 100, 10
Y_TARGET_MS, MODEL_TARGET_MS = 2_000, 50


def applications(n: int = N_APPS) -> list[dict]:
    """n chatbot answer sets rebuilt from the train part (seed 42); the pseudo-test set is not used."""
    import scorer
    import train as T
    X, _ = T.load_train()
    known = set(scorer.vehicle_models())
    X = X[(X.LTV > 0) & (X.LTV < 100) & X.Age.between(18, 60) & X.Pincode.notna()
          & X.Model_Description.isin(known) & X.Loan_Amount.between(15_000, 300_000)]
    rows = X.sample(n=n, random_state=RANDOM_STATE)
    apps = []
    for _, r in rows.iterrows():
        price = r.Loan_Amount / (r.LTV / 100)
        apps.append({"age": int(r.Age), "model": r.Model_Description, "price": price,
                     "down_payment": price - r.Loan_Amount, "pincode": r.Pincode,
                     "past_loans": r.PAST_LOANS_ACTIVE == "PAST_LOANS_ACTIVE", "employment": r.Employment_Type,
                     "salary": float(r.Net_salary) if pd.notna(r.Net_salary) else None})
    return apps


def timeit(fn, items) -> np.ndarray:
    """Milliseconds per call, one call per item."""
    out = np.empty(len(items))
    for i, it in enumerate(items):
        t0 = time.perf_counter()
        fn(it)
        out[i] = 1000 * (time.perf_counter() - t0)
    return out


def stats(ms: np.ndarray) -> dict:
    """p50/p95/p99/mean/max in ms."""
    return {"p50": np.percentile(ms, 50), "p95": np.percentile(ms, 95), "p99": np.percentile(ms, 99),
            "mean": ms.mean(), "max": ms.max()}


def main() -> None:
    """Load, warm up, time 100 applications at three levels, write the report."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    os.environ.setdefault("ABC_LOG_DB", str(ROOT / "logs" / "benchmark_unused.db"))
    import scorer
    t0 = time.perf_counter()
    b = scorer.load_bundle()
    load_s = time.perf_counter() - t0
    apps = applications(N_APPS)
    rows = [pd.DataFrame([scorer.build_row(a)]) for a in apps]
    model = b["model"]
    pipe = model                                   # calibration 'none': the deployed model is the Pipeline
    Z = [pipe[:-1].transform(r) for r in rows]     # pre-transformed rows for the model-only level
    est = pipe[-1]

    for i in range(WARMUP):                        # warm-up: caches, lazy imports, branch predictors
        est.predict_proba(Z[i])
        model.predict_proba(rows[i])
        scorer.decide(apps[i])

    res = {"model-only (LightGBM on a transformed row)": timeit(lambda z: est.predict_proba(z), Z),
           "pipeline (clean + features + model)": timeit(lambda r: model.predict_proba(r), rows),
           "end-to-end decide (policy + model + SHAP + bands)": timeit(scorer.decide, apps)}
    decisions = pd.Series([scorer.decide(a).decision for a in apps[:200]]).value_counts().to_dict()

    table = pd.DataFrame({k: stats(v) for k, v in res.items()}).T.round(2)
    print(f"bundle load {load_s:.2f} s (excluded) | {N_APPS} applications, {WARMUP} warm-up calls")
    print(table.to_string())

    set_theme()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for (name, ms), col in zip(res.items(), [BASE, GREY, DECLINE]):
        ax.hist(ms, bins=80, alpha=0.65, color=col, label=f"{name.split(' (')[0]} (p95 {np.percentile(ms, 95):.1f} ms)")
    ax.axvline(MODEL_TARGET_MS, color="#333333", ls="--", lw=1, label=f"model target {MODEL_TARGET_MS} ms")
    ax.set_xscale("log")
    ax.set_xlabel("Latency per application (ms, log scale)")
    ax.set_ylabel("Applications")
    ax.set_title(f"Scoring latency over {N_APPS:,} applications (single-row, warm)")
    ax.legend(fontsize=8, frameon=False)
    e2e = stats(res["end-to-end decide (policy + model + SHAP + bands)"])
    save(fig, "24_latency",
         f"Model-only p95 {stats(res['model-only (LightGBM on a transformed row)'])['p95']:.1f} ms (target < 50 ms); the "
         f"whole decision including SHAP reasons p95 {e2e['p95']:.0f} ms, about {100 * e2e['p95'] / Y_TARGET_MS:.0f}% of "
         "the 2-second end-to-end budget Y.")
    plt.close(fig)

    m95 = table.iloc[0]["p95"]
    lines = [f"# Latency (Day 8, {date.today().isoformat()})", "",
             f"Generated by `src/benchmark.py`: {N_APPS:,} applications rebuilt from the train part (seed 42), "
             f"each scored one at a time as the chatbot does, after loading the model bundle and {WARMUP} warm-up "
             f"calls. Bundle load time ({load_s:.2f} s, once per server process via `st.cache_resource`) is "
             "excluded from every number below.", "",
             f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical CPUs, "
             f"Python {platform.python_version()}, {platform.system()} {platform.release()}.", "",
             "| Level | p50 ms | p95 ms | p99 ms | mean ms | max ms |", "|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        lines.append(f"| {name} | {r.p50:.2f} | {r.p95:.2f} | {r.p99:.2f} | {r['mean']:.2f} | {r['max']:.2f} |")
    lines += ["", "Actual source employment and salary were retained; price/down payment reconstructed from loan and LTV.",
              "Warm server computation only. Browser rendering and network time were not measured. Y = 2 seconds remains a target.",
              "Human completion time of 102 seconds remains an estimate (n=0 timed participants).",
              "", f"Decision mix in first {min(200, len(apps))} sampled applications: {decisions}."]
    import json, hashlib
    evidence = {"sample_size": len(apps), "warmup": WARMUP, "seed": RANDOM_STATE,
                "model_sha256": hashlib.sha256((ROOT/'models/model.joblib').read_bytes()).hexdigest(),
                "dataset_sha256": hashlib.sha256((ROOT/'data/training_data.csv').read_bytes()).hexdigest(),
                "date": date.today().isoformat(), "bundle_load_seconds": load_s,
                "stats": {name: stats(values) for name, values in res.items()},
                "scope": "warm single-row server scoring; actual income and employment; no browser/network"}
    (REPORTS/'latency_current.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    (REPORTS / "latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"model p95 {m95:.2f} ms; end-to-end p95 {e2e['p95']:.1f} ms -> reports/latency.md")


if __name__ == "__main__":
    main()
