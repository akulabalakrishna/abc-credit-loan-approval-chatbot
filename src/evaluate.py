"""Day 6: calibration, SHAP plots, cost-based threshold and the one-time pseudo-test evaluation.

Order matters and is enforced:
1. out-of-fold (OOF) probabilities on the 80% train part for: uncalibrated, sigmoid, isotonic
   (calibrator fitted inside each outer fold by CalibratedClassifierCV, never on the scored rows);
2. pick the calibration, fit the final calibrated model on the whole train part, save it;
3. SHAP beeswarm / dependence plots and example explanations;
4. cost model + threshold sweep on the calibrated OOF probabilities -> threshold and bands FROZEN in
   models/metadata.json;
5. only then: score the pseudo-test set once (reports/evaluation.md). A guard file refuses a second
   scoring with a different threshold unless --force.

Run from the project root (about 20 minutes):
    python src/evaluate.py                      # all steps
    python src/evaluate.py --steps shap         # one step (later steps read cached results)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (average_precision_score, brier_score_loss, classification_report, confusion_matrix,
                             log_loss, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold

import train as T
from clean import ID_COL, RANDOM_STATE, REPORTS, ROOT, prepare_training_data, read_raw_csv
from eda import BASE, DECLINE, GREY, markdown_table, save, set_theme
from explain import CUSTOMER_GROUPS, GROUP_OF, base_pipeline, reasons_from_shap, shap_frame
from split import load_pseudo_test, load_split

MODELS = ROOT / "models"
UNCAL_PATH = MODELS / "model_uncalibrated.joblib"
OOF_PATH = REPORTS / "oof_predictions.csv"
SWEEP_PATH = REPORTS / "threshold_sweep.csv"
GUARD_PATH = REPORTS / ".pseudo_test_scored.json"
METHODS = ["none", "sigmoid", "isotonic"]            # simplest first
RECALL_TARGET = 0.60
REVIEW_MAX_SHARE = 0.10
INNER_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
LOG: list[str] = []


def say(*parts) -> None:
    """Print and keep the line for reports/day06_run_output.txt."""
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


# --------------------------------------------------------------------------- #
# Cost assumptions (every number used in the cost model lives here)
# --------------------------------------------------------------------------- #
def cost_assumptions(X: pd.DataFrame) -> dict:
    """Cost of a false approval (C_FN) and of a lost good customer (C_FP), in INR, with each assumption.

    The label is a past underwriting DECLINE, not an observed default, so C_FN is the expected loss
    of approving an applicant underwriting would have rejected.
    """
    loan = float(np.median(X.Loan_Amount.dropna()))
    a = {"loan_inr": round(loan),
         "loan_source": "median Loan_Amount of the 80% train part",
         "default_rate_if_wrongly_approved": 0.30,
         "default_rate_note": "assumed: share of underwriting-declined applicants who would default if approved",
         "loss_given_default": 0.40,
         "lgd_note": "assumed: secured two-wheeler loan, loss after repossession and resale (~60% recovery)",
         "net_margin_2y": 0.024,
         "margin_note": "assumed: net interest margin over the 24-month loan after funding, operating and "
                        "collection costs, as a share of the loan"}
    a["C_FN_inr"] = round(loan * a["default_rate_if_wrongly_approved"] * a["loss_given_default"])
    a["C_FP_inr"] = round(loan * a["net_margin_2y"])
    a["ratio"] = round(a["C_FN_inr"] / a["C_FP_inr"], 2)
    return a


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def best_params() -> dict:
    """Day 5 tuned LightGBM parameters (n_estimators already set)."""
    return T.final_params(json.loads(T.BEST_PARAMS_PATH.read_text(encoding="utf-8")))


def make_model(method: str):
    """Day 5 pipeline, optionally wrapped in CalibratedClassifierCV (ensemble=False: one model + one calibrator)."""
    base = T.build_pipeline("lgbm", "none", best_params())
    if method == "none":
        return base
    return CalibratedClassifierCV(base, method=method, cv=INNER_CV, ensemble=False)


def oof_predictions(X, y) -> pd.DataFrame:
    """OOF probabilities for each calibration method; each outer fold fits model (and calibrator) on its train rows."""
    out = pd.DataFrame({"y": y.values}, index=X.index)
    for m in METHODS:
        p = np.zeros(len(X))
        for tr, te in T.FOLDS.split(X, y):
            p[te] = make_model(m).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]
        out[m] = p
        say(f"  OOF {m:9s} ROC {roc_auc_score(y, p):.4f} | PR {average_precision_score(y, p):.4f} | "
            f"Brier {brier_score_loss(y, p):.5f}")
    return out


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error on equal-count bins (probabilities are concentrated near 0)."""
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"y": np.asarray(y), "p": p, "b": q.values})
    g = df.groupby("b").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    return float((g.n * (g.obs - g.pred).abs()).sum() / g.n.sum())


def calibration_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Brier, log-loss, ECE, mean predicted vs observed, ROC/PR-AUC per method (all OOF)."""
    rows = []
    for m in METHODS:
        p = oof[m].clip(1e-6, 1 - 1e-6)
        rows.append({"method": m, "brier": brier_score_loss(oof.y, p), "log_loss": log_loss(oof.y, p),
                     "ece": ece(oof.y, p), "mean_pred": p.mean(), "observed": oof.y.mean(),
                     "roc_auc": roc_auc_score(oof.y, p), "pr_auc": average_precision_score(oof.y, p)})
    return pd.DataFrame(rows).set_index("method")


def choose_calibration(tab: pd.DataFrame, min_gain: float = 0.0005) -> str:
    """Lowest Brier; a simpler method wins unless the better one improves Brier by >= min_gain."""
    pick = "none"
    for m in METHODS[1:]:
        if tab.loc[pick, "brier"] - tab.loc[m, "brier"] >= min_gain:
            pick = m
    return pick


def plot_reliability(oof: pd.DataFrame, tab: pd.DataFrame, pick: str) -> None:
    """Figure 19: reliability diagram (15 equal-count bins) + distribution of predicted probabilities."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    colors = {"none": GREY, "sigmoid": BASE, "isotonic": DECLINE}
    top = 0
    for m in METHODS:
        q = pd.qcut(oof[m].rank(method="first"), 15, labels=False)
        g = oof.groupby(q).agg(pred=(m, "mean"), obs=("y", "mean"))
        top = max(top, g.pred.max(), g.obs.max())
        a1.plot(100 * g.pred, 100 * g.obs, "o-", ms=4, color=colors[m],
                label=f"{m} (Brier {tab.loc[m, 'brier']:.5f}, ECE {100 * tab.loc[m, 'ece']:.2f} pp)")
    a1.plot([0, 100 * top], [0, 100 * top], "--", color="#333333", lw=1, label="perfect calibration")
    a1.set_xlabel("Mean predicted decline probability in bin (%)")
    a1.set_ylabel("Observed decline rate in bin (%)")
    a1.set_title("Reliability (out-of-fold, 15 equal-count bins)", fontsize=10)
    a1.legend(fontsize=8, frameon=False)
    a2.hist(100 * oof[pick], bins=60, color=BASE)
    a2.set_yscale("log")
    a2.set_xlabel(f"Predicted decline probability, {pick} (%)")
    a2.set_ylabel("Applications (log scale)")
    a2.set_title("How the probabilities are spread", fontsize=10)
    base = tab.loc["none"]
    save(fig, "19_reliability",
         f"Before calibration the model is already close to the diagonal (mean predicted {100 * base.mean_pred:.2f}% "
         f"vs observed {100 * base.observed:.2f}%, Brier {base.brier:.5f}); chosen: {pick} "
         f"(Brier {tab.loc[pick, 'brier']:.5f}). All points are out-of-fold: no calibrator saw the rows it is judged on.")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# SHAP plots
# --------------------------------------------------------------------------- #
def shap_plots(model, X: pd.DataFrame, n: int = 10_000) -> pd.DataFrame:
    """Figures 20 (beeswarm) and 21 (dependence); returns 10 example explanations."""
    import shap
    sample = X.sample(n=min(n, len(X)), random_state=RANDOM_STATE)
    Z, sv = shap_frame(model, sample)
    Zn = Z.copy()
    for c in Zn.columns:
        if isinstance(Zn[c].dtype, pd.CategoricalDtype):
            Zn[c] = Zn[c].cat.codes.replace(-1, np.nan).astype(float)
    plt.figure()
    shap.summary_plot(sv.values, Zn, max_display=14, show=False, plot_size=(9, 6))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP beeswarm: what pushes the decline score up (right) or down (left)", fontsize=10)
    top = sv.abs().mean().sort_values(ascending=False)
    save(fig, "20_shap_beeswarm",
         f"Strongest drivers by mean |SHAP|: {', '.join(top.index[:4])}. High LTV and large loans push risk up; an "
         "active past loan pulls it down. Categorical features are coloured by category code (colour has no order).")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    specs = [("LTV", "LTV (%)"), ("Loan_Amount", "Loan amount (INR)"), ("down_payment", "Down payment (INR)"),
             ("model_price", "Vehicle model price from lookup (INR)")]
    for ax, (f, lab) in zip(axes.ravel(), specs):
        ax.scatter(Z[f], sv[f], s=3, alpha=0.25, color=BASE)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_xlabel(lab)
        ax.set_ylabel("SHAP (log-odds of decline)")
        ax.set_title(f"Dependence: {f}", fontsize=10)
    fig.tight_layout()
    hi = sv.LTV[Z.LTV >= 90].mean()
    lo = sv.LTV[Z.LTV <= 70].mean()
    save(fig, "21_shap_dependence",
         f"LTV effect rises steeply: mean SHAP {lo:+.2f} for LTV <= 70% vs {hi:+.2f} for LTV >= 90%. loan_to_income "
         "is not plotted because salary was dropped on Day 4 (no gain, ΔAUC -0.0018); the loan-size features are shown instead.")
    plt.close(fig)

    ex = []
    for i in range(10):
        row = sv.iloc[i]
        p = float(model.predict_proba(sample.iloc[[i]])[0, 1])
        ex.append({"probability": round(p, 4), "LTV": round(float(sample.LTV.iloc[i]), 1),
                   "Loan_Amount": float(sample.Loan_Amount.iloc[i]), "past_loans": sample.PAST_LOANS_ACTIVE.iloc[i],
                   "customer_reasons": reasons_from_shap(row, 3, "customer", "risk"),
                   "internal_reasons": reasons_from_shap(row, 3, "internal", "risk")})
    return pd.DataFrame(ex)


# --------------------------------------------------------------------------- #
# Threshold
# --------------------------------------------------------------------------- #
def sweep(y, p, c_fn: float, c_fp: float, grid=None) -> pd.DataFrame:
    """Metrics per threshold t (p >= t = not auto-approved); counts and cost per 10,000 applications."""
    y = np.asarray(y)
    grid = np.round(np.arange(0.005, 0.995, 0.005), 3) if grid is None else grid
    n, pos = len(y), y.sum()
    rows = []
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int(pos - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / pos
        f = lambda b: (1 + b * b) * prec * rec / (b * b * prec + rec) if prec + rec else 0.0
        rows.append({"threshold": t, "approval_rate": 1 - pred.mean(), "recall": rec, "precision": prec,
                     "f1": f(1), "f2": f(2), "false_approvals_per_10k": 1e4 * fn / n,
                     "lost_good_per_10k": 1e4 * fp / n, "cost_per_10k_inr": 1e4 * (fn * c_fn + fp * c_fp) / n})
    return pd.DataFrame(rows)


def pick_thresholds(sw: pd.DataFrame) -> dict:
    """Named thresholds: cost-optimal, max F2, recall-constrained (cheapest with recall >= target), 0.5."""
    ok = sw[sw.recall >= RECALL_TARGET]
    return {"cost-optimal": sw.loc[sw.cost_per_10k_inr.idxmin()],
            "max F2": sw.loc[sw.f2.idxmax()],
            f"recall >= {RECALL_TARGET:.0%} (chosen)": ok.loc[ok.cost_per_10k_inr.idxmin()],
            "0.5": sw.iloc[(sw.threshold - 0.5).abs().argmin()]}


def bands(p: np.ndarray, y, t_approve: float) -> dict:
    """Approve p < t_approve; Review t_approve <= p < t_decline with Review <= 10% of volume; Decline above."""
    y = np.asarray(y)
    above = np.sort(p[p >= t_approve])
    k = int(np.floor(REVIEW_MAX_SHARE * len(p)))
    t_decline = float(above[k]) if k < len(above) else 1.0
    approve, decline = p < t_approve, p >= t_decline
    review = ~approve & ~decline
    pos = y.sum()
    return {"approve_below": round(float(t_approve), 4), "decline_at_or_above": round(t_decline, 4),
            "share": {"approve": float(approve.mean()), "review": float(review.mean()), "decline": float(decline.mean())},
            "declines_caught": {"auto_decline": float((decline & (y == 1)).sum() / pos),
                                "review": float((review & (y == 1)).sum() / pos)},
            "decline_rate_in_band": {"approve": float(y[approve].mean()), "review": float(y[review].mean()),
                                     "decline": float(y[decline].mean())}}


def plot_cost(sw5: pd.DataFrame, sweeps: dict, chosen: dict) -> None:
    """Figure 22: expected cost per 10,000 vs threshold at 3/5/10:1, and recall/precision/approval/F1/F2."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6))
    xmax = 0.4
    for (ratio, sw), col in zip(sweeps.items(), [GREY, BASE, DECLINE]):
        s = sw[sw.threshold <= xmax]
        a1.plot(s.threshold, s.cost_per_10k_inr / 1e5, color=col, lw=1.6, label=f"{ratio}:1")
        best = sw.loc[sw.cost_per_10k_inr.idxmin()]
        a1.plot(best.threshold, best.cost_per_10k_inr / 1e5, "o", color=col, ms=6)
    t = chosen["threshold"]
    for a in (a1, a2):
        a.axvline(t, color="#333333", ls=":", lw=1)
    a1.set_xlabel("Threshold (probability at or above which an application is not auto-approved)")
    a1.set_ylabel("Expected cost per 10,000 applications (INR lakh)")
    a1.set_title("Cost curve by C_FN : C_FP ratio (dots = minimum)", fontsize=10)
    a1.legend(fontsize=8, frameon=False, title="ratio", title_fontsize=8)
    s = sw5[sw5.threshold <= xmax]
    for col, c, lab in [("recall", DECLINE, "DECLINED recall"), ("precision", BASE, "precision"),
                        ("approval_rate", GREY, "approval rate"), ("f1", "#4E9F6E", "F1"), ("f2", "#8E6BB0", "F2")]:
        a2.plot(s.threshold, 100 * s[col], color=c, lw=1.6, label=lab)
    a2.axhline(100 * RECALL_TARGET, color=DECLINE, ls="--", lw=0.8)
    a2.set_xlabel("Threshold")
    a2.set_ylabel("%")
    a2.set_title("Recall, precision, approval rate, F1, F2 (out-of-fold)", fontsize=10)
    a2.legend(fontsize=8, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    save(fig, "22_cost_threshold",
         f"At 5:1 the cheapest threshold is {sweeps[5].loc[sweeps[5].cost_per_10k_inr.idxmin(), 'threshold']:.3f} but it catches only "
         f"{100 * sweeps[5].loc[sweeps[5].cost_per_10k_inr.idxmin(), 'recall']:.0f}% of declines; the chosen threshold "
         f"{t:.3f} (dotted) is the cheapest one that reaches the 60% recall target.")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Pseudo-test evaluation
# --------------------------------------------------------------------------- #
def ks_stat(y, p) -> float:
    """Kolmogorov-Smirnov: max distance between the score distributions of declines and approvals."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def lift_table(y, p, n: int = 10) -> pd.DataFrame:
    """Decile table, riskiest decile first: rows, declines, rate, lift, cumulative capture."""
    df = pd.DataFrame({"y": np.asarray(y), "p": p})
    df["decile"] = 10 - pd.qcut(df.p.rank(method="first"), n, labels=False)
    g = df.groupby("decile").agg(rows=("y", "size"), declines=("y", "sum"), min_p=("p", "min"), max_p=("p", "max"))
    g["decline_rate_%"] = (100 * g.declines / g.rows).round(2)
    g["lift"] = (g.declines / g.rows / df.y.mean()).round(2)
    g["cum_capture_%"] = (100 * g.declines.cumsum() / df.y.sum()).round(1)
    g["min_p"], g["max_p"] = g.min_p.round(4), g.max_p.round(4)
    return g


def bootstrap_ci(y, p, t: float, n_boot: int = 1000) -> dict:
    """95% bootstrap CIs for ROC-AUC, PR-AUC and recall at threshold t."""
    rng = np.random.default_rng(RANDOM_STATE)
    y, p = np.asarray(y), np.asarray(p)
    out = {"roc_auc": [], "pr_auc": [], "recall": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        out["roc_auc"].append(roc_auc_score(y[i], p[i]))
        out["pr_auc"].append(average_precision_score(y[i], p[i]))
        out["recall"].append(((p[i] >= t) & (y[i] == 1)).sum() / y[i].sum())
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def plot_pseudo_test(y, p, t: float, lift: pd.DataFrame) -> None:
    """Figure 23: ROC, PR, KS and cumulative gains on the pseudo-test set."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    fpr, tpr, thr = roc_curve(y, p)
    ax[0, 0].plot(fpr, tpr, color=BASE)
    ax[0, 0].plot([0, 1], [0, 1], "--", color=GREY)
    ax[0, 0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title=f"ROC (AUC {roc_auc_score(y, p):.4f})")
    pr, rc, _ = precision_recall_curve(y, p)
    ax[0, 1].plot(rc, pr, color=DECLINE)
    ax[0, 1].axhline(np.mean(y), ls="--", color=GREY, label=f"base rate {100 * np.mean(y):.2f}%")
    ax[0, 1].set(xlabel="Recall (DECLINED)", ylabel="Precision", title=f"Precision-recall (AP {average_precision_score(y, p):.4f})")
    ax[0, 1].legend(fontsize=8, frameon=False)
    ks_i = np.argmax(tpr - fpr)
    ax[1, 0].plot(thr[1:], tpr[1:], color=DECLINE, label="declines (TPR)")
    ax[1, 0].plot(thr[1:], fpr[1:], color=BASE, label="approvals (FPR)")
    ax[1, 0].vlines(thr[ks_i], fpr[ks_i], tpr[ks_i], color="#333333", lw=2, label=f"KS {tpr[ks_i] - fpr[ks_i]:.3f}")
    ax[1, 0].set_xlim(0, 0.3)
    ax[1, 0].set(xlabel="Threshold", ylabel="Share at or above threshold", title="KS separation")
    ax[1, 0].legend(fontsize=8, frameon=False)
    ax[1, 1].plot(np.r_[0, np.arange(1, 11) * 10], np.r_[0, lift["cum_capture_%"].values], "o-", color=BASE, label="model")
    ax[1, 1].plot([0, 100], [0, 100], "--", color=GREY, label="random")
    ax[1, 1].set(xlabel="Applications reviewed, riskiest first (%)", ylabel="Declines captured (%)", title="Cumulative gains")
    ax[1, 1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "23_pseudo_test",
         f"Pseudo-test (scored once, threshold frozen at {t:.3f} beforehand): the riskiest 10% of applications hold "
         f"{lift['cum_capture_%'].iloc[0]:.0f}% of declines (lift {lift['lift'].iloc[0]:.1f}x) and the riskiest 30% hold "
         f"{lift['cum_capture_%'].iloc[2]:.0f}%.")
    plt.close(fig)


def file_sha(path) -> str:
    """Short SHA-256 of a file."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def evaluate_pseudo_test(meta: dict, force: bool) -> dict:
    """Score the pseudo-test set once with the frozen model and threshold; write reports/evaluation.md parts."""
    t = meta["threshold"]
    if t is None:
        raise SystemExit("Threshold must be frozen in models/metadata.json before scoring the pseudo-test set.")
    if GUARD_PATH.exists():
        g = json.loads(GUARD_PATH.read_text(encoding="utf-8"))
        if (g["threshold"] != t or g["model_sha"] != file_sha(T.MODEL_PATH)) and not force:
            raise SystemExit(f"Pseudo-test already scored on {g['when']} with threshold {g['threshold']} and model "
                             f"{g['model_sha']}; refusing to re-score with a different threshold/model (use --force).")
        say(f"  note: pseudo-test was already scored on {g['when']}; re-running with the same frozen model/threshold")
    model = joblib.load(T.MODEL_PATH)
    Xt, yt = load_pseudo_test()
    p = model.predict_proba(Xt)[:, 1]
    GUARD_PATH.write_text(json.dumps({"when": datetime.now().isoformat(timespec="seconds"), "threshold": t,
                                      "model_sha": file_sha(T.MODEL_PATH), "n": len(yt)}), encoding="utf-8")
    pred = (p >= t).astype(int)
    b = meta["bands"]
    band = np.where(p < b["approve_below"], "approve", np.where(p >= b["decline_at_or_above"], "decline", "review"))
    res = {"n": int(len(yt)), "declines": int(yt.sum()), "roc_auc": roc_auc_score(yt, p),
           "pr_auc": average_precision_score(yt, p), "brier": brier_score_loss(yt, p), "ks": ks_stat(yt, p),
           "gini": 2 * roc_auc_score(yt, p) - 1, "ece": ece(yt, p), "mean_pred": float(p.mean()),
           "observed": float(yt.mean()), "recall": float((pred & (yt == 1)).sum() / yt.sum()),
           "precision": float((pred & (yt == 1)).sum() / max(pred.sum(), 1)), "approval_rate": float(1 - pred.mean()),
           "confusion": confusion_matrix(yt, pred).tolist(),
           "report": classification_report(yt, pred, target_names=["APPROVED", "DECLINED"], digits=3),
           "ci": bootstrap_ci(yt, p, t),
           "bands": pd.crosstab(pd.Series(band, name="band"), yt.rename("declined")).reindex(
               ["approve", "review", "decline"]).fillna(0).astype(int)}
    res["lift"] = lift_table(yt, p)
    plot_pseudo_test(yt, p, t, res["lift"])
    return res


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def write_threshold_md(a: dict, table: pd.DataFrame, sens: pd.DataFrame, bd: dict, chosen: dict, cal: str) -> None:
    """reports/threshold.md: assumptions, comparison table, sensitivity, bands, justification."""
    t = chosen["threshold"]
    L = [f"# Decision threshold (Day 6, {date.today().isoformat()})", "",
         f"All numbers come from **out-of-fold** probabilities ({cal} calibration) on the 80% train part "
         f"(86,727 rows). The pseudo-test set was not used to choose anything here.", "",
         "## Cost assumptions", "",
         "| Item | Value | Basis |", "|---|---|---|",
         f"| Typical loan | INR {a['loan_inr']:,} | {a['loan_source']} |",
         f"| Default rate if a would-be-declined applicant is approved | {a['default_rate_if_wrongly_approved']:.0%} | {a['default_rate_note']} |",
         f"| Loss given default | {a['loss_given_default']:.0%} | {a['lgd_note']} |",
         f"| Net margin on a good 24-month loan | {a['net_margin_2y']:.1%} of the loan | {a['margin_note']} |",
         f"| **C_FN** (false approval) | **INR {a['C_FN_inr']:,}** | loan × default rate × LGD |",
         f"| **C_FP** (good customer lost) | **INR {a['C_FP_inr']:,}** | loan × net margin |",
         f"| **Ratio C_FN : C_FP** | **{a['ratio']:.1f} : 1** | |", "",
         "The target is a past underwriting **decline**, not an observed default; C_FN is therefore the expected "
         "loss from approving someone underwriting would have rejected. These are planning assumptions, not ABC "
         "Credit figures; the sensitivity table shows how the answer moves.", "",
         "## Threshold comparison (per 10,000 applications, cost at 5:1)", "",
         "| Rule | Threshold | Approval rate | DECLINED recall | Precision | F2 | False approvals | Lost good customers | Cost (INR lakh) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in table.iterrows():
        L.append(f"| {name} | {r.threshold:.3f} | {100 * r.approval_rate:.1f}% | {100 * r.recall:.1f}% | "
                 f"{100 * r.precision:.1f}% | {r.f2:.3f} | {r.false_approvals_per_10k:.0f} | {r.lost_good_per_10k:.0f} | "
                 f"{r.cost_per_10k_inr / 1e5:.2f} |")
    L += ["", "## Sensitivity to the cost ratio", "",
          "| C_FN : C_FP | Cost-optimal threshold | Recall there | Approval rate there | Extra cost of the chosen threshold |",
          "|---|---|---|---|---|"]
    for _, r in sens.iterrows():
        L.append(f"| {r.ratio:.0f} : 1 | {r.threshold:.3f} | {100 * r.recall:.1f}% | {100 * r.approval_rate:.1f}% | "
                 f"{100 * r.extra_cost_pct:+.1f}% |")
    implied = (1 - t) / t
    L += ["", f"For calibrated probabilities a threshold t is cost-optimal when C_FN : C_FP = (1 − t) / t. The chosen "
          f"t = {t:.3f} is therefore optimal for a ratio of about **{implied:.0f} : 1**.", "",
          "## Approve / Review / Decline bands (chatbot)", "",
          "| Band | Rule | Share of applications | Decline rate in band | Share of all declines |", "|---|---|---|---|---|",
          f"| Approve | p < {bd['approve_below']:.4f} | {100 * bd['share']['approve']:.1f}% | "
          f"{100 * bd['decline_rate_in_band']['approve']:.2f}% | {100 * (1 - bd['declines_caught']['auto_decline'] - bd['declines_caught']['review']):.1f}% |",
          f"| Review (credit officer) | {bd['approve_below']:.4f} ≤ p < {bd['decline_at_or_above']:.4f} | "
          f"{100 * bd['share']['review']:.1f}% | {100 * bd['decline_rate_in_band']['review']:.2f}% | {100 * bd['declines_caught']['review']:.1f}% |",
          f"| Decline | p ≥ {bd['decline_at_or_above']:.4f} | {100 * bd['share']['decline']:.1f}% | "
          f"{100 * bd['decline_rate_in_band']['decline']:.2f}% | {100 * bd['declines_caught']['auto_decline']:.1f}% |", "",
          "## Justification", "",
          f"The project requires DECLINED recall ≥ 60%. With the assumed 5:1 costs the cheapest threshold "
          f"({table.iloc[0].threshold:.3f}) catches only {100 * table.iloc[0].recall:.0f}% of the applications underwriting "
          f"declined, so we choose the **cheapest threshold that meets the recall target: t = {t:.3f}**. It catches "
          f"{100 * chosen['recall']:.1f}% of declines while auto-approving {100 * chosen['approval_rate']:.1f}% of applicants. "
          f"The price is {100 * sens.loc[sens.ratio == 5, 'extra_cost_pct'].iloc[0]:.0f}% more expected cost than the 5:1 optimum, "
          f"which is the cost of the business rule; it is the right choice if a missed decline really costs about "
          f"{implied:.0f}× a lost customer, or if regulatory/portfolio-quality limits make recall a hard constraint. "
          f"In the chatbot, applications at or above t are not auto-declined: the riskiest ones (p ≥ "
          f"{bd['decline_at_or_above']:.4f}) are declined and the next {100 * bd['share']['review']:.0f}% go to a credit "
          "officer, so no customer is declined by a borderline score alone. Ages outside 18–60 are declined by the "
          "policy rule before scoring."]
    (REPORTS / "threshold.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_evaluation_md(cal_tab: pd.DataFrame, cal: str, res: dict, meta: dict, examples: pd.DataFrame) -> None:
    """reports/evaluation.md: calibration (OOF) + pseudo-test results + example explanations."""
    t = meta["threshold"]
    ci = res["ci"]
    cm = res["confusion"]
    L = [f"# Evaluation (Day 6, {date.today().isoformat()})", "",
         "## 1. Calibration (out-of-fold on the 80% train part)", "",
         "| Method | Brier | Log-loss | ECE (pp) | Mean predicted | Observed | ROC-AUC | PR-AUC |",
         "|---|---|---|---|---|---|---|---|"]
    for m, r in cal_tab.iterrows():
        L.append(f"| {m}{' (chosen)' if m == cal else ''} | {r.brier:.5f} | {r.log_loss:.4f} | {100 * r.ece:.2f} | "
                 f"{100 * r.mean_pred:.2f}% | {100 * r.observed:.2f}% | {r.roc_auc:.4f} | {r.pr_auc:.4f} |")
    L += ["", "Figure: `reports/figures/19_reliability.png`. Calibrators were fitted by CalibratedClassifierCV "
          "(5 inner folds, ensemble=False) inside each outer fold, so no probability was judged on rows its "
          "calibrator saw.", "",
          f"## 2. Pseudo-test set (scored once; model and threshold t = {t:.3f} frozen before scoring)", "",
          f"{res['n']:,} applications, {res['declines']:,} declined ({100 * res['observed']:.2f}%).", "",
          "| Metric | Pseudo-test | 95% bootstrap CI | Train-part CV (Day 5/6) |", "|---|---|---|---|",
          f"| ROC-AUC | **{res['roc_auc']:.4f}** | {ci['roc_auc'][0]:.4f}–{ci['roc_auc'][1]:.4f} | {cal_tab.loc[cal, 'roc_auc']:.4f} |",
          f"| PR-AUC | **{res['pr_auc']:.4f}** | {ci['pr_auc'][0]:.4f}–{ci['pr_auc'][1]:.4f} | {cal_tab.loc[cal, 'pr_auc']:.4f} |",
          f"| Gini (2·AUC − 1) | {res['gini']:.4f} | | {2 * cal_tab.loc[cal, 'roc_auc'] - 1:.4f} |",
          f"| KS | {res['ks']:.4f} | | |",
          f"| Brier | {res['brier']:.5f} | | {cal_tab.loc[cal, 'brier']:.5f} |",
          f"| ECE (pp) | {100 * res['ece']:.2f} | | {100 * cal_tab.loc[cal, 'ece']:.2f} |",
          f"| Mean predicted vs observed | {100 * res['mean_pred']:.2f}% vs {100 * res['observed']:.2f}% | | |",
          f"| **DECLINED recall at t** | **{100 * res['recall']:.1f}%** | {100 * ci['recall'][0]:.1f}–{100 * ci['recall'][1]:.1f}% | "
          f"{100 * meta['threshold_oof']['recall']:.1f}% (target ≥ 60%) |",
          f"| Precision at t | {100 * res['precision']:.1f}% | | {100 * meta['threshold_oof']['precision']:.1f}% |",
          f"| Approval rate at t | {100 * res['approval_rate']:.1f}% | | {100 * meta['threshold_oof']['approval_rate']:.1f}% |", "",
          "### Confusion matrix at t (rows = actual, columns = predicted)", "",
          "| | Predicted APPROVED | Predicted DECLINED |", "|---|---|---|",
          f"| Actual APPROVED | {cm[0][0]:,} | {cm[0][1]:,} |", f"| Actual DECLINED | {cm[1][0]:,} | {cm[1][1]:,} |", "",
          "### Classification report at t", "", "```", res["report"].rstrip(), "```", "",
          "### Decile lift (riskiest first)", "", markdown_table(res["lift"]), "",
          "### Approve / Review / Decline bands", "", markdown_table(res["bands"].rename(columns={0: "approved", 1: "declined"})), "",
          "Figure: `reports/figures/23_pseudo_test.png` (ROC, PR, KS, gains).", "",
          "## 3. Example explanations (train-part sample)", "",
          "Customer reasons use only factors the applicant can act on; internal reasons (for the officer and the log) "
          "may include location and age.", "",
          "| p | LTV | Loan | Past loans | Customer reasons | Internal reasons |", "|---|---|---|---|---|---|"]
    for r in examples.itertuples():
        L.append(f"| {r.probability:.3f} | {r.LTV} | {r.Loan_Amount:,.0f} | {r.past_loans} | "
                 f"{'<br>'.join(r.customer_reasons)} | {'<br>'.join(r.internal_reasons)} |")
    (REPORTS / "evaluation.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    """Run calibration -> SHAP -> threshold (frozen) -> pseudo-test, in that order."""
    ap = argparse.ArgumentParser(description="Day 6 calibration, SHAP, threshold and pseudo-test evaluation")
    ap.add_argument("--steps", default="oof,calibrate,shap,threshold,evaluate")
    ap.add_argument("--force", action="store_true", help="allow re-scoring the pseudo-test with a new threshold")
    args = ap.parse_args(argv)
    steps = set(args.steps.split(","))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    set_theme()
    X, y = T.load_train()
    say(f"Day 6 run {date.today().isoformat()} | train part {len(X):,} rows | steps {sorted(steps)}")

    if "oof" in steps:
        say("Out-of-fold probabilities (outer 5-fold; calibrators fitted inside each fold):")
        oof_predictions(X, y).to_csv(OOF_PATH, index=False)
    oof = pd.read_csv(OOF_PATH)
    cal_tab = calibration_table(oof)
    cal = choose_calibration(cal_tab)
    say(f"Calibration (OOF): " + " | ".join(f"{m} Brier {r.brier:.5f} ECE {100 * r.ece:.2f}pp" for m, r in cal_tab.iterrows())
        + f" -> chosen: {cal}")

    if "calibrate" in steps:
        plot_reliability(oof, cal_tab, cal)
        if cal != "none" and not UNCAL_PATH.exists():
            UNCAL_PATH.write_bytes(T.MODEL_PATH.read_bytes())          # keep the Day 5 model only if calibration changes it
        elif cal == "none":
            UNCAL_PATH.unlink(missing_ok=True)                          # would be a byte-identical duplicate
        model = make_model(cal).fit(X, y)
        joblib.dump(model, T.MODEL_PATH)
        say(f"  saved model (calibration: {cal}) -> models/model.joblib")
    model = joblib.load(T.MODEL_PATH)

    ex_path = REPORTS / "explanation_examples.json"
    if "shap" in steps:
        examples = shap_plots(model, X)
        examples.to_json(ex_path, orient="records", indent=1)
        for r in examples.head(3).itertuples():
            say(f"  example p={r.probability:.3f} LTV={r.LTV} -> {r.customer_reasons}")
    examples = pd.read_json(ex_path)

    meta = json.loads(T.META_PATH.read_text(encoding="utf-8"))
    if "threshold" in steps:
        a = cost_assumptions(X)
        p = oof[cal].to_numpy()
        sweeps = {r: sweep(y, p, a["C_FP_inr"] * r, a["C_FP_inr"]) for r in (3, 5, 10)}
        sw5 = sweeps[5]
        sw5.to_csv(SWEEP_PATH, index=False)
        named = pick_thresholds(sw5)
        table = pd.DataFrame(named).T
        chosen = named[f"recall >= {RECALL_TARGET:.0%} (chosen)"]
        sens = []
        for r, sw in sweeps.items():
            best = sw.loc[sw.cost_per_10k_inr.idxmin()]
            at_t = sw.iloc[(sw.threshold - chosen.threshold).abs().argmin()]
            sens.append({"ratio": r, "threshold": best.threshold, "recall": best.recall, "approval_rate": best.approval_rate,
                         "extra_cost_pct": at_t.cost_per_10k_inr / best.cost_per_10k_inr - 1})
        sens = pd.DataFrame(sens)
        bd = bands(p, y.to_numpy(), float(chosen.threshold))
        plot_cost(sw5, sweeps, chosen)
        write_threshold_md(a, table, sens, bd, chosen, cal)
        for name, r in table.iterrows():
            say(f"  {name:24s} t={r.threshold:.3f} approve {100 * r.approval_rate:.1f}% recall {100 * r.recall:.1f}% "
                f"precision {100 * r.precision:.1f}% cost {r.cost_per_10k_inr / 1e5:.2f} lakh/10k")
        say("  sensitivity: " + "; ".join(f"{r.ratio:.0f}:1 -> t={r.threshold:.3f} recall {100 * r.recall:.1f}% "
                                          f"(chosen t costs {100 * r.extra_cost_pct:+.1f}%)" for r in sens.itertuples()))
        say(f"  bands: approve <{bd['approve_below']}, review <{bd['decline_at_or_above']}, shares "
            f"{ {k: round(v, 3) for k, v in bd['share'].items()} }, declines caught {bd['declines_caught']}")
        meta.update({
            "model_version": "1.1.0", "updated": date.today().isoformat(),
            "calibration": {"method": cal, "fitted_with": "CalibratedClassifierCV(cv=5 stratified, ensemble=False)",
                            "oof_brier_uncalibrated": cal_tab.loc["none", "brier"], "oof_brier_chosen": cal_tab.loc[cal, "brier"]},
            "threshold": round(float(chosen.threshold), 4),
            "threshold_rule": f"cheapest threshold (5:1 cost) with out-of-fold DECLINED recall >= {RECALL_TARGET:.0%}",
            "threshold_oof": {k: round(float(chosen[k]), 4) for k in ["recall", "precision", "approval_rate", "f2"]},
            "bands": {"approve_below": bd["approve_below"], "decline_at_or_above": bd["decline_at_or_above"],
                      "oof_share": bd["share"]},
            "cost_assumptions": a})
        meta.pop("threshold_note", None)
        T.META_PATH.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
        say(f"  threshold {meta['threshold']} frozen in models/metadata.json (version 1.1.0)")

    if "evaluate" in steps:
        say("Pseudo-test evaluation (one time):")
        res = evaluate_pseudo_test(meta, args.force)
        say(f"  ROC {res['roc_auc']:.4f} PR {res['pr_auc']:.4f} KS {res['ks']:.4f} Gini {res['gini']:.4f} Brier "
            f"{res['brier']:.5f} | recall@t {100 * res['recall']:.1f}% (CI {100 * res['ci']['recall'][0]:.1f}-"
            f"{100 * res['ci']['recall'][1]:.1f}) precision {100 * res['precision']:.1f}% approve {100 * res['approval_rate']:.1f}%")
        say("  confusion", res["confusion"])
        write_evaluation_md(cal_tab, cal, res, meta, examples)
        meta["pseudo_test"] = {k: round(float(res[k]), 4) for k in ["roc_auc", "pr_auc", "ks", "gini", "brier", "recall",
                                                                      "precision", "approval_rate"]}
        meta["pseudo_test"]["n"] = res["n"]
        T.META_PATH.write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
        say("Wrote reports/evaluation.md and updated models/metadata.json")
    (REPORTS / "day06_run_output.txt").open("a", encoding="utf-8").write("\n".join(LOG) + "\n\n")


if __name__ == "__main__":
    main()
