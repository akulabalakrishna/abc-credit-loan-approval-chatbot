"""Day 10: benchmark the chosen model against simple baselines on the pseudo-test set.

    python src/baselines.py

The brief (objective b) asks for accuracy, precision and recall "above a benchmark level". Every method is
scored on the same 21,682 pseudo-test rows that the 80% model never saw:

  approve-all            -> the accuracy benchmark (94.7%) that catches nobody
  random declines        -> same decline rate as the model; mean of 100 seeded draws
  LTV-only rule          -> decline the highest-LTV applicants, same decline rate as the model
  logistic regression    -> same 5 questions, fitted on the 80% train part, same decline rate as the model
  our model, t = 0.07    -> the frozen production threshold
  our model, max-accuracy threshold -> chosen on out-of-fold predictions (never on the pseudo-test rows)

Rate-matched baselines decline exactly as many applicants as the model, so precision and recall compare like
with like. Nothing here is tuned on the pseudo-test rows. Also writes data/predictions_pseudo_test.csv: the
provisional project output format (ID, probability_declined, Decision) produced by predict.py on unseen rows.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from clean import ID_COL, RANDOM_STATE, REPORTS, ROOT, TARGET, read_raw_csv  # noqa: E402
from split import load_pseudo_test  # noqa: E402
from predict import predict_frame  # noqa: E402
from split import load_split  # noqa: E402

MODEL_80 = ROOT / "models" / "model_80pct.joblib"
META_PATH = ROOT / "models" / "metadata.json"
OUT_MD = REPORTS / "baselines.md"
OUT_JSON = REPORTS / "baselines.json"
PRED_PATH = ROOT / "data" / "predictions_pseudo_test.csv"
N_RANDOM = 100


def evaluated_model_path() -> Path:
    """The model whose hold-out numbers are reported: the 80% model (model.joblib is the 100% refit)."""
    return MODEL_80 if MODEL_80.exists() else T.MODEL_PATH


def top_share(score: np.ndarray, rate: float) -> np.ndarray:
    """1 for the ``rate`` share of rows with the highest score (ties broken by row order, deterministic)."""
    k = int(round(rate * len(score)))
    pred = np.zeros(len(score), dtype=int)
    pred[np.argsort(-score, kind="stable")[:k]] = 1
    return pred


def metrics(y: np.ndarray, pred: np.ndarray, c_fn: float, c_fp: float) -> dict:
    """Threshold metrics for the DECLINED class plus approval rate and expected cost per application (INR)."""
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "approval_rate": 1 - pred.mean(), "fn": fn, "fp": fp, "cost_per_app": (c_fn * fn + c_fp * fp) / len(y)}


def accuracy_max_threshold() -> float:
    """Threshold that maximises out-of-fold accuracy (Day 6 OOF file); never looks at the pseudo-test rows."""
    oof = pd.read_csv(REPORTS / "oof_predictions.csv")
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    acc = [((oof["none"] >= t).astype(int) == oof["y"]).mean() for t in grid]
    return float(grid[int(np.argmax(acc))])


def run() -> pd.DataFrame:
    """Score every method on the pseudo-test rows and return the comparison table."""
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    t, cost = meta["threshold"], meta["cost_assumptions"]
    c_fn, c_fp = cost["C_FN_inr"], cost["C_FP_inr"]
    Xt, yt = load_pseudo_test()
    y = yt.to_numpy()

    model = joblib.load(evaluated_model_path())
    p = model.predict_proba(Xt)[:, 1]
    pred_model = (p >= t).astype(int)
    rate = pred_model.mean()

    rng = np.random.default_rng(RANDOM_STATE)
    rand = pd.DataFrame([metrics(y, (rng.random(len(y)).argsort().argsort() < round(rate * len(y))).astype(int),
                                 c_fn, c_fp) for _ in range(N_RANDOM)]).mean().to_dict()

    ltv = pd.to_numeric(Xt["LTV"], errors="coerce").fillna(0).to_numpy()
    Xtr, ytr = T.load_train()
    logreg = T.build_pipeline("logreg", "none").fit(Xtr, ytr)
    p_lr = logreg.predict_proba(Xt)[:, 1]
    t_acc = accuracy_max_threshold()

    rows = [
        ("Approve everyone", "-", metrics(y, np.zeros(len(y), dtype=int), c_fn, c_fp)),
        (f"Random declines (mean of {N_RANDOM} draws)", "same decline rate", rand),
        ("LTV-only rule (decline highest LTV)", "same decline rate", metrics(y, top_share(ltv, rate), c_fn, c_fp)),
        ("Logistic regression, same 5 questions", "same decline rate", metrics(y, top_share(p_lr, rate), c_fn, c_fp)),
        (f"Our model, max-accuracy threshold (t = {t_acc:.2f}, from OOF)", f"t = {t_acc:.2f}",
         metrics(y, (p >= t_acc).astype(int), c_fn, c_fp)),
        (f"**Our model, chosen threshold (t = {t})**", f"t = {t}", metrics(y, pred_model, c_fn, c_fp)),
    ]
    df = pd.DataFrame([{"method": m, "cut_off": c, **r} for m, c, r in rows])
    df.attrs.update(rate=float(rate), t=t, t_acc=t_acc, c_fn=c_fn, c_fp=c_fp, n=len(y), declines=int(y.sum()))
    return df


def write_predictions(meta: dict) -> dict:
    """Hidden-test format on unseen rows: raw pseudo-test rows (Decision removed) -> predict.predict_frame."""
    raw = read_raw_csv()
    ids = set(load_split()["test_ids"])
    raw = raw[raw[ID_COL].astype(str).isin(ids)].drop(columns=[TARGET])
    out, summary = predict_frame(raw.reset_index(drop=True), joblib.load(evaluated_model_path()), meta)
    out.to_csv(PRED_PATH, index=False)
    return summary


def write_md(df: pd.DataFrame) -> None:
    """reports/baselines.md with the table and the reading of it."""
    a = df.attrs
    lines = ["# Benchmarks on the pseudo-test set (Day 10)", "",
             f"All methods are scored on the same {a['n']:,} pseudo-test rows ({a['declines']:,} declined) that the "
             f"evaluated (80%) model never saw. Rate-matched methods decline exactly the model's share "
             f"({100 * a['rate']:.1f}% of applicants), so precision and recall compare like with like. Cost per "
             f"application uses the Day 6 assumptions (missed decline INR {a['c_fn']:,}, wrongly declined good "
             f"applicant INR {a['c_fp']:,}).", "",
             "| Method | Cut-off | Accuracy | Precision (DECLINED) | Recall (DECLINED) | F1 | Approval rate | "
             "Expected cost / application |", "|---|---|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.method} | {r.cut_off} | {100 * r.accuracy:.1f}% | {100 * r.precision:.1f}% | "
                     f"{100 * r.recall:.1f}% | {r.f1:.3f} | {100 * r.approval_rate:.1f}% | INR {r.cost_per_app:,.0f} |")
    m = df.iloc[-1]
    rnd, ltv, lr, acc, allapp = df.iloc[1], df.iloc[2], df.iloc[3], df.iloc[4], df.iloc[0]
    breakeven = m.fp / (allapp.fn - m.fn)
    lines += ["", "**Reading the table**", "",
              f"- **Accuracy is the wrong benchmark.** Approve-everyone scores {100 * allapp.accuracy:.1f}% "
              f"but catches 0 of {a['declines']:,} risky applicants. Maximising out-of-fold accuracy picks "
              f"t = {a['t_acc']:.2f}, which also approves everyone: on this data, chasing accuracy means switching the "
              f"model off.",
              f"- **Against fair benchmarks the model wins.** It declines the same share as each rate-matched "
              f"baseline. Its precision is {m.precision / rnd.precision:.1f}x random "
              f"({100 * m.precision:.1f}% vs {100 * rnd.precision:.1f}%) and {m.precision / ltv.precision:.2f}x the "
              f"LTV-only rule ({100 * ltv.precision:.1f}%). Recall is {100 * m.recall:.1f}% vs "
              f"{100 * rnd.recall:.1f}% and {100 * ltv.recall:.1f}%.",
              f"- **Logistic regression ties at this operating point** (precision {100 * lr.precision:.1f}%, recall "
              f"{100 * lr.recall:.1f}%). The 5 questions carry most of the signal, so the model family matters less "
              f"than the question choice. LightGBM was kept because it had the best CV PR-AUC (reports/"
              f"model_comparison.md), it reads unseen categories natively, and it gives exact per-applicant SHAP "
              f"reasons. The gain over a linear model is small, and the report says so.",
              f"- **Cost: approve-everyone is cheaper under the assumed 5:1 costs** (INR {allapp.cost_per_app:,.0f} vs "
              f"INR {m.cost_per_app:,.0f} per application), as reports/threshold.md already shows. t = {a['t']} "
              f"beats approve-all only when a missed decline costs more than {breakeven:.1f}x a lost good customer "
              f"(FP {int(m.fp):,} / FN avoided {int(allapp.fn - m.fn):,}). The threshold is set by the 60% recall target, "
              f"not by the 5:1 assumption.", ""]
    df.attrs["breakeven_ratio"] = float(breakeven)
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> pd.DataFrame:
    """Run the benchmark, write the reports and the pseudo-test predictions file."""
    df = run()
    write_md(df)
    OUT_JSON.write_text(json.dumps({"attrs": df.attrs, "rows": df.to_dict(orient="records")}, indent=1,
                                   default=float), encoding="utf-8")
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    summary = write_predictions(meta)
    show = df.drop(columns=["fn", "fp"]).copy()
    for c in ["accuracy", "precision", "recall", "approval_rate"]:
        show[c] = (100 * show[c]).round(1)
    print(show.round(3).to_string(index=False))
    print(f"wrote {OUT_MD.relative_to(ROOT)}; predictions -> {PRED_PATH.relative_to(ROOT)} {summary}")
    return df


if __name__ == "__main__":
    main()
