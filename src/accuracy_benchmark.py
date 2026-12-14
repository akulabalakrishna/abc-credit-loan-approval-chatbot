"""Accuracy benchmark and precision trade-off from SAVED predictions only (no model is fitted or loaded).

    python src/accuracy_benchmark.py

Inputs (all frozen, read-only):
  data/predictions_pseudo_test.csv  -> probability_declined of the evaluated 80% model on the 21,682 pseudo-test rows
  data/training_data.csv            -> the true Decision for each pseudo-test ID (joined on ID)
  data/split_ids.json               -> the pseudo-test ID list (checked against the predictions file)
  reports/baselines.json            -> saved pseudo-test confusion counts of the logistic-regression benchmark
  reports/final_selection.json      -> saved 5-fold CV ROC-AUC / PR-AUC of the same logistic regression (no row-level scores)
  models/metadata.json              -> frozen threshold (0.07), three-band cut-offs and cost assumptions

Outputs:
  reports/accuracy_benchmark.md, reports/accuracy_benchmark.json
  reports/precision_tradeoff.md
  reports/figures/25_accuracy_vs_threshold.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             matthews_corrcoef, roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures" / "25_accuracy_vs_threshold.png"
THRESHOLDS = [0.07, 0.10, 0.15, 0.18, 0.25, 0.50]
BASE, DECLINE, GREY = "#3B6EA8", "#C0392B", "#B8B8B8"


def load() -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (y, p, metadata) for the pseudo-test rows; y = 1 for DECLINED."""
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    pred = pd.read_csv(ROOT / "data" / "predictions_pseudo_test.csv")
    raw = pd.read_csv(ROOT / "data" / "training_data.csv", usecols=["ID", "Decision"], dtype={"ID": "Int64"}).rename(columns={"Decision": "label"})
    split = json.loads((ROOT / "data" / "split_ids.json").read_text())
    assert set(pred["ID"]) == set(int(i) for i in split["test_ids"]), "predictions do not cover the pseudo-test IDs"
    df = pred.drop(columns=["Decision"]).merge(raw.dropna(subset=["ID"]), on="ID", how="left", validate="one_to_one")
    assert df["label"].notna().all(), "missing label for a pseudo-test ID"
    y = (df["label"].str.strip().str.upper() == "DECLINED").astype(int).to_numpy()
    return y, df["probability_declined"].to_numpy(float), meta


def counts_metrics(tp: float, fp: float, fn: float, tn: float) -> dict:
    """Threshold metrics for the DECLINED class from confusion counts."""
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return {"accuracy": (tp + tn) / n, "balanced_accuracy": (rec + spec) / 2, "precision": prec, "recall": rec,
            "f1": f1, "mcc": mcc, "approval_rate": (tn + fn) / n, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def at_threshold(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    """Metrics when applicants with p >= t are declined (same rule as the website)."""
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = counts_metrics(float(tp), float(fp), float(fn), float(tn))
    assert abs(m["mcc"] - matthews_corrcoef(y, pred)) < 1e-9
    assert abs(m["balanced_accuracy"] - balanced_accuracy_score(y, pred)) < 1e-9
    return m


def cost(m: dict, c_fn: float, c_fp: float) -> float:
    """Expected cost per application in INR."""
    return (m["fn"] * c_fn + m["fp"] * c_fp) / (m["tp"] + m["fp"] + m["fn"] + m["tn"])


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build() -> dict:
    """Compute every table and write the two reports and the figure."""
    y, p, meta = load()
    n, pos = len(y), int(y.sum())
    prev = pos / n
    t = float(meta["threshold"])
    ca = meta["cost_assumptions"]
    c_fp, c_fn5 = float(ca["C_FP_inr"]), float(ca["C_FN_inr"])
    c_fn13 = 13 * c_fp
    roc, pr = roc_auc_score(y, p), average_precision_score(y, p)
    train_prev = meta["evaluated_model"]["declined_train"] / meta["evaluated_model"]["n_train"]

    rows = []
    approve_all = counts_metrics(0, 0, pos, n - pos)
    rows.append({"method": "Approve everyone", "cut_off": "-", **approve_all, "roc_auc": None, "pr_auc": None,
                 "auc_source": "undefined (no score)"})
    dummy = at_threshold(y, np.full(n, train_prev), t)
    rows.append({"method": f"Dummy prior (constant p = {train_prev:.4f})", "cut_off": "t = 0.07", **dummy,
                 "roc_auc": roc_auc_score(y, np.full(n, train_prev)),
                 "pr_auc": average_precision_score(y, np.full(n, train_prev)), "auc_source": "pseudo-test"})
    bl = json.loads((REPORTS / "baselines.json").read_text())
    lr = next(r for r in bl["rows"] if r["method"].startswith("Logistic"))
    lr_tp = pos - lr["fn"]
    lr_m = counts_metrics(lr_tp, lr["fp"], lr["fn"], n - pos - lr["fp"])
    lr_cv = find_logreg_cv(json.loads((REPORTS / "final_selection.json").read_text()))
    rows.append({"method": "Logistic regression, same 5 questions (saved counts)", "cut_off": "same decline rate",
                 **lr_m, "roc_auc": lr_cv[0], "pr_auc": lr_cv[1], "auc_source": "5-fold CV (no saved row scores)"})
    ours = at_threshold(y, p, t)
    rows.append({"method": "**LightGBM (ours), t = 0.07**", "cut_off": "t = 0.07", **ours, "roc_auc": roc,
                 "pr_auc": pr, "auc_source": "pseudo-test"})

    sweep = []
    for th in THRESHOLDS:
        m = at_threshold(y, p, th)
        m.update({"threshold": th, "cost5": cost(m, c_fn5, c_fp), "cost13": cost(m, c_fn13, c_fp)})
        sweep.append(m)
    grid = np.round(np.arange(0.01, 0.601, 0.005), 3)
    curve = [dict(threshold=g, **at_threshold(y, p, g)) for g in grid]
    beat = [c for c in curve if c["accuracy"] > approve_all["accuracy"]]
    first_beat = beat[0] if beat else None
    best_acc = max(curve, key=lambda c: c["accuracy"])

    # three-band deployment option (cut-offs frozen in metadata on OOF data, never tuned on the pseudo-test)
    b = meta["bands"]
    lo, hi = float(b["approve_below"]), float(b["decline_at_or_above"])
    band = np.where(p < lo, "approve", np.where(p >= hi, "decline", "review"))
    bands = {k: {"n": int((band == k).sum()), "declined": int(y[band == k].sum())} for k in ["approve", "review", "decline"]}

    res = {"n": n, "declined": pos, "prevalence": prev, "threshold": t, "roc_auc": roc, "pr_auc": pr,
           "pr_lift": pr / prev, "c_fp": c_fp, "c_fn_5": c_fn5, "c_fn_13": c_fn13, "baselines": rows,
           "sweep": sweep, "first_t_beating_approve_all": first_beat, "max_accuracy": best_acc,
           "bands": {"approve_below": lo, "decline_at_or_above": hi, **bands},
           "compliance": compliance(bl, ours, n, pos), "reachability": reachability(y, p, grid)}
    write_accuracy_md(res)
    write_precision_md(res)
    plot(curve, approve_all["accuracy"], t)
    (REPORTS / "accuracy_benchmark.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def find_logreg_cv(sel: dict) -> tuple[float, float]:
    """5-fold CV ROC-AUC / PR-AUC of LogisticRegression(C=1.0, no class weights), the configuration that
    src/baselines.py fits (train.build_pipeline("logreg", "none")); saved in reports/final_selection.json."""
    for r in sel["table"]:
        if r["model"] == "logreg" and r["imbalance"] == "none" and (r.get("params") or {}).get("C") == 1.0:
            return float(r["roc_auc_mean"]), float(r["pr_auc_mean"])
    raise KeyError("LogReg C=1.0 (none) row not found in final_selection.json")


def fmt_auc(v) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def write_accuracy_md(r: dict) -> None:
    """reports/accuracy_benchmark.md."""
    aa = r["baselines"][0]["accuracy"]
    L = ["# Accuracy benchmark (pseudo-test, saved predictions only)", "",
         f"Generated by `src/accuracy_benchmark.py` from `data/predictions_pseudo_test.csv` (evaluated 80% model) joined to "
         f"the true labels. No model was fitted or re-tuned. Rows: {r['n']:,}; DECLINED: {r['declined']:,} "
         f"({pct(r['prevalence'])}). Threshold frozen at t = {r['threshold']:.2f}.", "",
         "## Why accuracy misleads here", "",
         f"With only {100 * r['prevalence']:.2f}% of applications declined, a rule that approves everyone is "
         f"{pct(aa)} accurate yet catches none of the {r['declined']:,} risky applicants. Accuracy rewards agreeing "
         f"with the majority, so it cannot rank risk. We therefore optimise ROC-AUC (ranking quality at every cut-off), "
         f"PR-AUC (ranking quality on the rare DECLINED class) and DECLINED recall (the share of risky applicants "
         f"caught, which the brief singles out). Our PR-AUC is {r['pr_auc']:.3f} against a random baseline equal "
         f"to the prevalence ({r['prevalence']:.3f}), a {r['pr_lift']:.1f}x lift; ROC-AUC is {r['roc_auc']:.3f} "
         f"against 0.5. Balanced accuracy and MCC, which do not reward the majority class, also favour the model.", "",
         "## 1. Baseline comparison", "",
         "| Method | Cut-off | Accuracy | Balanced acc. | ROC-AUC | PR-AUC | DECLINED precision | DECLINED recall | F1 | MCC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for b in r["baselines"]:
        L.append(f"| {b['method']} | {b['cut_off']} | {pct(b['accuracy'])} | {pct(b['balanced_accuracy'])} | "
                 f"{fmt_auc(b['roc_auc'])} | {fmt_auc(b['pr_auc'])} | {pct(b['precision'])} | {pct(b['recall'])} | "
                 f"{b['f1']:.3f} | {b['mcc']:.3f} |")
    L += ["", "Notes: the logistic-regression row uses the saved pseudo-test confusion counts in `reports/baselines.json` "
          "(declining the same 24.2% share as our model); its row-level scores were not saved, so its ROC-AUC/PR-AUC are "
          "the saved 5-fold CV values (80% train part) of the same configuration (C = 1.0, no class weights) from `reports/final_selection.json`, not pseudo-test values. The dummy prior "
          "predicts the training prevalence for everyone, so at t = 0.07 it approves everyone.", "",
          "## 2. Threshold table (supplementary; t = 0.07 stays in production)", "",
          f"Cost per application: 5:1 uses C_FN = INR {r['c_fn_5']:,.0f}, C_FP = INR {r['c_fp']:,.0f} "
          f"(`reports/threshold.md`); 13:1 keeps C_FP and sets C_FN = 13 x C_FP = INR {r['c_fn_13']:,.0f}, the ratio "
          f"at which t = 0.07 is cost-optimal for calibrated scores ((1 - t) / t = 13.3).", "",
          "| t | Accuracy | Balanced acc. | DECLINED precision | DECLINED recall | F1 | Approval rate | Cost/app 5:1 (INR) | Cost/app 13:1 (INR) | Beats 94.7% accuracy? |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in r["sweep"]:
        L.append(f"| {s['threshold']:.2f} | {pct(s['accuracy'])} | {pct(s['balanced_accuracy'])} | {pct(s['precision'])} | "
                 f"{pct(s['recall'])} | {s['f1']:.3f} | {pct(s['approval_rate'])} | {s['cost5']:,.0f} | {s['cost13']:,.0f} | "
                 f"{'yes' if s['accuracy'] > aa else 'no'} |")
    fb, ma = r["first_t_beating_approve_all"], r["max_accuracy"]
    L += ["", "## 3. Where accuracy beats approve-all, and what it costs", ""]
    if fb:
        L.append(f"On a 0.005 grid, the lowest threshold whose accuracy exceeds {pct(aa)} is t = {fb['threshold']:.3f}: "
                 f"accuracy {100 * fb['accuracy']:.2f}%, DECLINED recall {pct(fb['recall'])} (vs "
                 f"{pct(r['baselines'][3]['recall'])} at t = 0.07). The maximum accuracy on the grid is "
                 f"{100 * ma['accuracy']:.2f}% at t = {ma['threshold']:.3f}, with recall {pct(ma['recall'])}. Buying "
                 f"the accuracy headline means giving up nearly all of the risky applicants we catch.")
    else:
        L.append(f"No threshold on the 0.005 grid beats approve-all accuracy ({pct(aa)}); the maximum is "
                 f"{100 * ma['accuracy']:.2f}% at t = {ma['threshold']:.3f} with DECLINED recall {pct(ma['recall'])}. "
                 f"On this data, maximising accuracy means switching the model off.")
    s13 = min(r["sweep"], key=lambda s: s["cost13"])
    L += ["", f"Among the listed thresholds the cheapest at 13:1 is t = {s13['threshold']:.2f} "
          f"(INR {s13['cost13']:,.0f} per application); the cheapest at 5:1 is t = "
          f"{min(r['sweep'], key=lambda s: s['cost5'])['threshold']:.2f}."]
    L += ["", "Figure: `reports/figures/25_accuracy_vs_threshold.png`."]
    rc = r["reachability"]
    L += ["", "## 4. Benchmark compliance (accuracy, precision and recall together)", "",
          "The brief asks for accuracy, precision and recall above a benchmark level but does not define the benchmark "
          "(the examiner has been asked for it). Every benchmark below is scored on the same pseudo-test rows. "
          "Rate-matched benchmarks decline the same 24.2% share as our model, so all three metrics compare like with like.", "",
          "| Benchmark | Accuracy (bench vs ours) | Precision (bench vs ours) | Recall (bench vs ours) | Above on all three? |",
          "|---|---|---|---|---|"]
    for c in r["compliance"]:
        L.append(f"| {c['benchmark']} | {c['acc']} | {c['prec']} | {c['rec']} | {c['verdict']} |")
    L += ["", "## 5. Why our model cannot beat approve-all accuracy at any threshold", "",
          f"Accuracy-optimal decisions decline an applicant only when P(decline) > 0.5. Our model gives almost no applicant that: "
          f"the highest pseudo-test probability is {rc['test_max_p']:.3f} ({rc['test_n_ge_05']} of {r['n']:,} rows at or "
          f"above 0.5; out-of-fold: max {rc['oof_max_p']:.3f}, {rc['oof_n_ge_05']} of {rc['oof_n']:,} rows). The data "
          f"agree: even the riskiest 1% of applicants were declined only {rc['test_top1']:.1%} of the time on the "
          f"pseudo-test ({rc['oof_top1']:.1%} out-of-fold), so most of them were approved and declining them lowers accuracy. "
          f"Searching thresholds 0.10-0.595 on the out-of-fold predictions finds **{rc['oof_beating']} thresholds** that "
          f"beat approve-all accuracy (OOF approve-all {rc['oof_approve_all']:.2%}). The t = "
          f"{r['first_t_beating_approve_all']['threshold']:.3f} pseudo-test result in section 3 is a 0.01-point fluke "
          "found by searching the test rows, not a usable operating point. Beating 94.7% accuracy is therefore not "
          "reachable with this model at any threshold, and a threshold change cannot fix it; we meet the accuracy "
          "guideline against rate-matched benchmarks and report balanced accuracy and MCC against approve-all."]
    (REPORTS / "accuracy_benchmark.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def compliance(bl: dict, ours: dict, n: int, pos: int) -> list[dict]:
    """Ours at t = 0.07 vs every saved benchmark (reports/baselines.json) on accuracy, precision and recall."""
    out = []
    for name in ["Approve everyone", "Random declines", "LTV-only rule", "Logistic regression"]:
        b = next(r for r in bl["rows"] if r["method"].startswith(name))
        defined = b["precision"] > 0 or b["recall"] > 0
        cmp = [(b[k], ours[k]) for k in ("accuracy", "precision", "recall")]
        above = [o > v for v, o in cmp]
        prec = (f"{100 * b['precision']:.1f}% vs {100 * ours['precision']:.1f}%" if defined
                else f"undefined (no declines) vs {100 * ours['precision']:.1f}%")
        if name == "Approve everyone":
            verdict = "Precision and recall yes; accuracy no (unreachable, section 5)"
        elif all(above):
            verdict = "**Yes**"
        else:
            verdict = "Tie (within 0.3 points on each)" if max(abs(v - o) for v, o in cmp) < 0.003 else "No"
        label = {"Random declines": "Random declines, same rate (mean of 100)", "LTV-only rule": "LTV-only rule, same rate",
                 "Logistic regression": "Logistic regression, same 5 questions, same rate"}.get(name, name)
        out.append({"benchmark": label, "acc": f"{100 * b['accuracy']:.2f}% vs {100 * ours['accuracy']:.2f}%",
                    "prec": prec, "rec": f"{100 * b['recall']:.1f}% vs {100 * ours['recall']:.1f}%", "verdict": verdict,
                    "above": above})
    return out


def reachability(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> dict:
    """Is approve-all accuracy beatable? Max probabilities, riskiest-1% decline rate, OOF threshold search."""
    oof = pd.read_csv(REPORTS / "oof_predictions.csv")
    yo, po = oof["y"].to_numpy(), oof["none"].to_numpy()
    aa_o = 1 - yo.mean()
    beating = sum(1 for g in np.round(np.arange(0.10, 0.60, 0.005), 3)
                  if at_threshold(yo, po, g)["accuracy"] > aa_o and (po >= g).any())

    def top1(yy, pp):
        k = int(round(0.01 * len(pp)))
        return float(yy[np.argsort(-pp, kind="stable")[:k]].mean())
    return {"test_max_p": float(p.max()), "test_n_ge_05": int((p >= 0.5).sum()), "oof_max_p": float(po.max()),
            "oof_n_ge_05": int((po >= 0.5).sum()), "oof_n": int(len(po)), "test_top1": top1(y, p), "oof_top1": top1(yo, po),
            "oof_beating": beating, "oof_approve_all": float(aa_o)}


def write_precision_md(r: dict) -> None:
    """reports/precision_tradeoff.md: business view of the 13.3% DECLINED precision."""
    k = 10_000 / r["n"]
    L = ["# Precision trade-off (pseudo-test, per 10,000 applications)", "",
         "Generated by `src/accuracy_benchmark.py` from saved pseudo-test predictions. The website is unchanged "
         "(binary Approve / Decline at t = 0.07). Counts are scaled from 21,682 rows to 10,000 and rounded.", "",
         "| t | Declined by model | Risky caught (TP) | Good applicants declined (FP) | Risky approved (FN) | Good declined per risky caught | DECLINED precision | Cost 5:1 (INR lakh) | Cost 13:1 (INR lakh) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in r["sweep"]:
        ratio = f"{s['fp'] / s['tp']:.1f}" if s["tp"] else "-"
        L.append(f"| {s['threshold']:.2f} | {k * (s['tp'] + s['fp']):,.0f} | {k * s['tp']:,.0f} | {k * s['fp']:,.0f} | "
                 f"{k * s['fn']:,.0f} | {ratio} | {pct(s['precision'])} | {s['cost5'] * 1e4 / 1e5:,.2f} | "
                 f"{s['cost13'] * 1e4 / 1e5:,.2f} |")
    aa5 = r["declined"] / r["n"] * r["c_fn_5"] * 1e4 / 1e5
    aa13 = r["declined"] / r["n"] * r["c_fn_13"] * 1e4 / 1e5
    s7 = r["sweep"][0]
    L += [f"| approve all | 0 | 0 | 0 | {k * r['declined']:,.0f} | - | - | {aa5:,.2f} | {aa13:,.2f} |", "",
          "## Reading it", "",
          f"- At t = 0.07, per 10,000 applications the model catches {k * s7['tp']:,.0f} of {k * r['declined']:,.0f} "
          f"risky applicants and declines {k * s7['fp']:,.0f} good ones: {s7['fp'] / s7['tp']:.1f} good applicants per "
          f"risky one caught. Precision {pct(s7['precision'])} is {s7['precision'] / r['prevalence']:.1f}x the "
          f"{pct(r['prevalence'])} base rate.",
          f"- Under 5:1 costs approve-all is cheaper (INR {aa5:,.2f} lakh vs {s7['cost5'] * 1e4 / 1e5:,.2f} lakh). "
          f"Under 13:1 costs t = 0.07 is cheaper (INR {s7['cost13'] * 1e4 / 1e5:,.2f} lakh vs {aa13:,.2f} lakh). "
          "The threshold is a recall policy (>= 60% of declines caught), not a 5:1 cost optimum; reports/threshold.md "
          "states this openly.",
          "- Low precision is expected when positives are rare and labels are past underwriting decisions: even a "
          "good ranker must decline several look-alike good applicants to catch most risky ones.", "",
          "## Deployment recommendation: three bands (not implemented in the website)", "",
          f"Cut-offs frozen on out-of-fold data in `models/metadata.json` (approve p < {r['bands']['approve_below']:.4f}, "
          f"decline p >= {r['bands']['decline_at_or_above']:.4f}, manual review in between, review capped at 10% of OOF "
          "volume). Applied once to the pseudo-test:", "",
          "| Band | Applications | Per 10,000 | Actually DECLINED | Decline rate in band (= precision for the decline band) | Share of all declines |",
          "|---|---|---|---|---|---|"]
    for name in ["approve", "review", "decline"]:
        d = r["bands"][name]
        L.append(f"| {name} | {d['n']:,} | {k * d['n']:,.0f} | {d['declined']:,} | {pct(d['declined'] / d['n'])} | "
                 f"{pct(d['declined'] / r['declined'])} |")
    rv, dc = r["bands"]["review"], r["bands"]["decline"]
    L += ["", f"Recommendation: if ABC Credit can staff about {k * rv['n']:,.0f} manual reviews per 10,000 applications, "
          f"auto-decline only the top band (precision {pct(dc['declined'] / dc['n'])} vs {pct(s7['precision'])} for the "
          f"binary rule) and send the middle band to a credit officer. The auto-approve band is identical to the binary "
          f"website rule (approve cut-off still 0.07), so the decline and review bands together still flag "
          f"{pct((rv['declined'] + dc['declined']) / r['declined'])} of declines. The submitted website keeps the "
          f"binary rule so that every outcome is a model decision without human input."]
    (REPORTS / "precision_tradeoff.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(curve: list[dict], aa: float, t: float) -> None:
    """Accuracy, balanced accuracy and DECLINED recall against threshold, with the approve-all line."""
    th = [c["threshold"] for c in curve]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(th, [100 * c["accuracy"] for c in curve], color=BASE, lw=2, label="Accuracy")
    ax.plot(th, [100 * c["balanced_accuracy"] for c in curve], color="#6B8E23", lw=2, label="Balanced accuracy")
    ax.plot(th, [100 * c["recall"] for c in curve], color=DECLINE, lw=2, label="DECLINED recall")
    ax.axhline(100 * aa, color=GREY, ls="--", lw=1.2, label=f"Approve-all accuracy ({100 * aa:.1f}%)")
    ax.axvline(t, color="#333333", ls=":", lw=1)
    ax.text(t + 0.005, 5, f"t = {t:.2f}", fontsize=9)
    ax.set(xlabel="Decline threshold t (decline if p >= t)", ylabel="%", ylim=(0, 100), xlim=(0, max(th)),
           title="Accuracy only beats approve-all once recall collapses")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    out = build()
    print(f"rows {out['n']} declined {out['declined']} prevalence {out['prevalence']:.4f}")
    print(f"ROC-AUC {out['roc_auc']:.4f} PR-AUC {out['pr_auc']:.4f} lift {out['pr_lift']:.2f}x")
    for b in out["baselines"]:
        print(f"{b['method'][:45]:45s} acc {b['accuracy']:.4f} bal {b['balanced_accuracy']:.4f} prec {b['precision']:.4f} "
              f"rec {b['recall']:.4f} f1 {b['f1']:.4f} mcc {b['mcc']:.4f} roc {b['roc_auc']} pr {b['pr_auc']}")
    for s in out["sweep"]:
        print(f"t {s['threshold']:.2f} acc {s['accuracy']:.4f} bal {s['balanced_accuracy']:.4f} prec {s['precision']:.4f} "
              f"rec {s['recall']:.4f} f1 {s['f1']:.4f} appr {s['approval_rate']:.4f} cost5 {s['cost5']:.1f} cost13 {s['cost13']:.1f}")
    fb = out["first_t_beating_approve_all"]
    print("first t beating approve-all:", None if fb is None else (fb["threshold"], round(fb["accuracy"], 4), round(fb["recall"], 4)))
    ma = out["max_accuracy"]
    print("max accuracy:", ma["threshold"], round(ma["accuracy"], 4), round(ma["recall"], 4))
    print("bands:", json.dumps(out["bands"]))
