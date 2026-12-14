"""Day 4: choose the minimal chatbot question set and prove it keeps >= 99% of full-model ROC-AUC.

Steps (all on the 80% train part; the pseudo-test IDs in data/split_ids.json are never read):
1. build the vehicle/pincode lookups and save them to models/;
2. compare pincode encodings (drop / 1-digit / 3-digit category / out-of-fold target encodings);
3. greedy forward selection over QUESTIONS (not columns) with LightGBM, 5-fold stratified CV;
4. realism check (lookup price instead of the true price), SHAP and grouped permutation importance;
5. figures 15-16, reports/questions.md, CSVs and reports/day04_run_output.txt.

Run from the project root (about 25 minutes; forward selection is cached, --fresh recomputes it):
    python src/questions.py [--fresh] [--quick]
"""
from __future__ import annotations

import argparse
import sys
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from clean import RANDOM_STATE, REPORTS, DataCleaner, prepare_training_data, read_raw_csv
from eda import BASE, DECLINE, GREY, markdown_table, save, set_theme
from features import (CANDIDATES, DEFAULT_PIN_ENCODING, EMI_RATE_PA, EMI_TENURE_M, PIN_ENCODINGS, QUESTIONS,
                      build_lookups, feature_question, make_model_pipeline, save_lookups)
from split import train_part

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
TARGET_SHARE = 0.99
OVERHEAD_S = 30          # greeting + consent (15 s) and reading the decision (15 s): assumption
POLICY_ONLY = ("employment", "salary")   # Day 7: asked for the affordability rule only, not model inputs (salary skipped for STU/NONEARNMEM)
CHAT_ORDER = ["age", "vehicle", "down_payment", "salary", "pincode", "past_loans", "employment",
              "qualification", "residence"]
SIMPLICITY = ["drop", "pin1_cat", "pin3_cat", "pin3_te", "pin_te"]
PIN_LABELS = {"drop": "drop (tier from pincode only)", "pin1_cat": "1-digit region (category)",
              "pin3_cat": "3-digit prefix (category, rare -> OTHER)",
              "pin3_te": "3-digit prefix, out-of-fold target encoding",
              "pin_te": "full pincode, out-of-fold target encoding"}
LOG: list[str] = []


def say(*parts) -> None:
    """Print and keep the line for reports/day04_run_output.txt."""
    line = " ".join(str(p) for p in parts)
    print(line, flush=True)
    LOG.append(line)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def cv_eval(X: pd.DataFrame, y: pd.Series, questions, pincode_encoding: str) -> dict:
    """5-fold stratified CV of the full pipeline (cleaner, features, encoder, LightGBM fitted per fold)."""
    aucs, prs = [], []
    for tr, te in FOLDS.split(X, y):
        pipe = make_model_pipeline(questions, pincode_encoding).fit(X.iloc[tr], y.iloc[tr])
        p = pipe.predict_proba(X.iloc[te])[:, 1]
        aucs.append(roc_auc_score(y.iloc[te], p))
        prs.append(average_precision_score(y.iloc[te], p))
    return {"auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs, ddof=1)),
            "pr_mean": float(np.mean(prs)), "pr_sd": float(np.std(prs, ddof=1)),
            "fold_aucs": [round(a, 4) for a in aucs]}


def compare_pincode(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, str]:
    """CV AUC of the all-question model under each pincode encoding; pick the leak-safe winner.

    Winner = highest mean AUC, unless a simpler encoding is within 1 fold-SD of it.
    """
    rows = []
    for enc in SIMPLICITY:
        r = cv_eval(X, y, CANDIDATES, enc)
        rows.append({"encoding": enc, "description": PIN_LABELS[enc], **r})
        say(f"  pincode {enc:9s} ROC-AUC {r['auc_mean']:.4f} ± {r['auc_sd']:.4f} | PR-AUC {r['pr_mean']:.4f}")
    df = pd.DataFrame(rows)
    best = df.loc[df.auc_mean.idxmax()]
    close = df[df.auc_mean >= best.auc_mean - best.auc_sd]
    winner = min(close.encoding, key=SIMPLICITY.index)
    df["chosen"] = df.encoding.eq(winner)
    return df, winner


def forward_select(X: pd.DataFrame, y: pd.Series, enc: str) -> pd.DataFrame:
    """Greedy forward selection over questions: every step adds the question with the best mean CV AUC.

    Returns every (step, candidate) evaluation; the chosen one per step has ``chosen`` = True.
    """
    selected, remaining, rows = [], list(CANDIDATES), []
    for k in range(1, len(CANDIDATES) + 1):
        trials = []
        for q in remaining:
            r = cv_eval(X, y, selected + [q], enc)
            trials.append({"k": k, "candidate": q, "questions": "+".join(selected + [q]), **r})
        best = max(trials, key=lambda t: t["auc_mean"])
        for t in trials:
            t["chosen"] = t is best
        rows += trials
        selected.append(best["candidate"])
        remaining.remove(best["candidate"])
        say(f"  k={k}: + {best['candidate']:13s} ROC-AUC {best['auc_mean']:.4f} ± {best['auc_sd']:.4f} "
            f"PR-AUC {best['pr_mean']:.4f}")
    return pd.DataFrame(rows)


def evaluate_chosen(X: pd.DataFrame, y: pd.Series, questions: list[str], enc: str, seed: int = RANDOM_STATE) -> dict:
    """Per fold: base AUC, AUC with the lookup price (chatbot realism) and grouped permutation AUC drops."""
    rng = np.random.default_rng(seed)
    base, lookup, perm = [], [], {q: [] for q in questions}
    for tr, te in FOLDS.split(X, y):
        pipe = make_model_pipeline(questions, enc).fit(X.iloc[tr], y.iloc[tr])
        Xte, yte = X.iloc[te], y.iloc[te]
        auc = roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1])
        base.append(auc)
        pipe.set_params(features__price_source="lookup")
        lookup.append(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]))
        pipe.set_params(features__price_source="true")
        for q in questions:
            Xp = Xte.copy()
            order = rng.permutation(len(Xp))
            for col in QUESTIONS[q]["raw"]:                 # shuffle all of a question's inputs together
                Xp[col] = Xp[col].to_numpy()[order]
            perm[q].append(auc - roc_auc_score(yte, pipe.predict_proba(Xp)[:, 1]))
    return {"base": base, "lookup": lookup, "perm": perm}


def shap_by_question(X: pd.DataFrame, y: pd.Series, questions: list[str], enc: str, n: int = 10_000) -> tuple[pd.Series, str]:
    """Mean |SHAP| per question for the chosen model fitted on the whole train part (10k-row sample)."""
    pipe = make_model_pipeline(questions, enc).fit(X, y)
    sample = X.sample(n=min(n, len(X)), random_state=RANDOM_STATE)
    Z = pipe[:-1].transform(sample)
    model = pipe[-1]
    try:
        import shap
        vals = shap.TreeExplainer(model).shap_values(Z)
        vals = vals[1] if isinstance(vals, list) else vals
        method = f"shap {shap.__version__} TreeExplainer"
    except Exception as exc:                                # LightGBM's own exact TreeSHAP as fallback
        vals = model.booster_.predict(Z, pred_contrib=True)[:, :-1]
        method = f"LightGBM pred_contrib (TreeSHAP); shap failed: {type(exc).__name__}"
    per_feature = pd.Series(np.abs(vals).mean(axis=0), index=Z.columns)
    return per_feature.groupby(per_feature.index.map(feature_question)).sum().sort_values(ascending=False), method


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_auc_vs_questions(steps: pd.DataFrame, full: dict, k_star: int) -> None:
    """Figure 15: CV ROC-AUC (mean ± SD over 5 folds) against the number of questions, with a 99% line."""
    fig, ax = plt.subplots(figsize=(9, 5))
    k = steps.k.to_numpy()
    colors = [DECLINE if kk == k_star else BASE for kk in k]
    ax.errorbar(k, steps.auc_mean, yerr=steps.auc_sd, fmt="-", color=BASE, ecolor="#333333", capsize=4, lw=1.5,
                zorder=1)
    ax.scatter(k, steps.auc_mean, c=colors, s=55, zorder=2)
    for kk, m in zip(k, steps.auc_mean):
        ax.annotate(f"{m:.3f}", (kk, m), textcoords="offset points", xytext=(7, -12), ha="left", fontsize=8)
    thr = TARGET_SHARE * full["auc_mean"]
    ax.axhline(full["auc_mean"], color=GREY, ls="--", lw=1.2, label=f"full model, 9 questions ({full['auc_mean']:.4f})")
    ax.axhline(thr, color=DECLINE, ls="--", lw=1.2, label=f"99% of full ({thr:.4f})")
    ax.axvline(k_star, color=DECLINE, ls=":", lw=1)
    ax.set_xticks(k, [f"{kk}\n+{q.replace('_', ' ')}" for kk, q in zip(k, steps.candidate)], fontsize=8)
    ax.set_xlabel("Number of questions asked (question added at this step)")
    ax.set_ylabel("ROC-AUC (5-fold CV, mean ± 1 SD)")
    ax.set_title("How many questions does the model need?")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    row = steps.set_index("k").loc[k_star]
    save(fig, "15_auc_vs_questions",
         f"{k_star} questions reach ROC-AUC {row.auc_mean:.4f}, {100 * row.auc_mean / full['auc_mean']:.1f}% of the "
         f"full 9-question model ({full['auc_mean']:.4f}), and stay above the 99% line even after subtracting one "
         "standard error. The curve is flat after that, so later questions add "
         "time but almost no risk signal. Greedy forward selection on the 80% train part, LightGBM, 5-fold CV.")
    plt.close(fig)


def plot_importance(shap_q: pd.Series, perm: dict, method: str) -> None:
    """Figure 16: SHAP share and grouped permutation AUC drop per question, side by side."""
    order = shap_q.index.tolist()
    pm = pd.Series({q: np.mean(v) for q, v in perm.items()}).reindex(order)
    ps = pd.Series({q: np.std(v, ddof=1) for q, v in perm.items()}).reindex(order)
    share = 100 * shap_q / shap_q.sum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    ypos = np.arange(len(order))[::-1]
    a1.barh(ypos, share.values, color=BASE)
    for yv, v in zip(ypos, share.values):
        a1.text(v + 0.5, yv, f"{v:.1f}%", va="center", fontsize=8)
    a1.set_yticks(ypos, [q.replace("_", " ") for q in order])
    a1.set_xlabel("Share of mean |SHAP| (%)")
    a1.set_title("SHAP (train part, 10k sample)", fontsize=10)
    a2.barh(ypos, pm.values, xerr=ps.values, color=DECLINE, ecolor="#333333", capsize=3)
    for yv, v in zip(ypos, pm.values):
        a2.text(max(v, 0) + 0.002, yv + 0.25, f"{v:.4f}", va="center", fontsize=8)
    a2.set_xlabel("ROC-AUC drop when the question is shuffled")
    a2.set_title("Grouped permutation (5 held-out folds)", fontsize=10)
    top_s, top_p = order[:3], pm.sort_values(ascending=False).index[:3].tolist()
    agree = "the same top 3" if set(top_s) == set(top_p) else f"top 3 differ ({top_s} vs {top_p})"
    save(fig, "16_question_importance",
         f"Both methods give {agree}: {', '.join(q.replace('_', ' ') for q in top_s)}. "
         f"SHAP method: {method}. Permutation shuffles all inputs of a question together on each held-out fold.")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_questions_md(chosen: list[str], k_star: int, full: dict, full_gender: dict, chosen_res: dict,
                       steps: pd.DataFrame, trials: pd.DataFrame, pin_df: pd.DataFrame, enc: str, ev: dict,
                       shap_q: pd.Series, extra: dict, ranking: pd.DataFrame) -> None:
    """Write reports/questions.md: question table, X, derived fields, dropped fields with numbers."""
    asked = [q for q in CHAT_ORDER if q in chosen]
    policy = [q for q in POLICY_ONLY if q not in chosen]
    model_s = sum(QUESTIONS[q]["seconds"] for q in asked)
    policy_s = sum(QUESTIONS[q]["seconds"] for q in policy)
    seconds = model_s + policy_s
    X_s = seconds + OVERHEAD_S
    ratio = chosen_res["auc_mean"] / full["auc_mean"]
    lines = [f"# Chatbot question set (Day 4, {date.today().isoformat()})", "",
             f"Generated by `src/questions.py`. All numbers: LightGBM, 5-fold stratified CV on the 80% train part "
             f"({extra['n_train']:,} rows); the 20% pseudo-test set was not used.", "",
             "## Questions asked", "",
             "| # | Question | Field | Input type | Validation rule | Seconds |", "|---|---|---|---|---|---|"]
    for i, q in enumerate(asked, 1):
        m = QUESTIONS[q]
        lines.append(f"| {i} | {m['text']} | {m['field']} | {m['input']} | {m['validation']} | {m['seconds']} |")
    for i, q in enumerate(policy, len(asked) + 1):
        m = QUESTIONS[q]
        lines.append(f"| {i} | {m['text']} *(policy rule only, not a model input; Day 7)* | {m['field']} | "
                     f"{m['input']} | {m['validation']} | {m['seconds']} |")
    lines += [f"| | Greeting, consent, reading the decision | — | — | — | {OVERHEAD_S} |",
              f"| | **Total = X** | | | | **{X_s} s ({X_s / 60:.1f} min)** |", "",
              "## Why this many questions (X)", "",
              f"- Full model, all 9 allowed questions: ROC-AUC **{full['auc_mean']:.4f} ± {full['auc_sd']:.4f}**, "
              f"PR-AUC {full['pr_mean']:.4f}.",
              f"- Chosen {len(chosen)} questions: ROC-AUC **{chosen_res['auc_mean']:.4f} ± {chosen_res['auc_sd']:.4f}**, "
              f"PR-AUC {chosen_res['pr_mean']:.4f} = **{100 * ratio:.2f}% of full** (target ≥ 99%).",
              f"- Greedy curve (`reports/figures/15_auc_vs_questions.png`): the mean first crosses the 99% line at "
              f"k = {extra['k_min']}; the stricter rule used here (mean − 1 standard error must clear the line, so "
              f"the choice is not made on a margin smaller than fold noise) gives **k = {k_star}**."
              + extra.get("policy_note", ""),
              f"- X = {model_s} s for the {len(asked)} model questions + {policy_s} s for the {len(policy)} "
              f"affordability-rule questions (Day 7) + {OVERHEAD_S} s overhead = **{X_s} s**, inside the 2-minute "
              f"target (students and non-earning members skip the salary question). "
              "Seconds per question are assumptions (text matching + price confirm 17 s, amount 12 s, "
              "pincode 10 s, age 8 s, Y/N 5 s).",
              "- Each further question would add ≥ 6 s for the ROC-AUC change shown under *Dropped fields*.",
              f"- Chatbot realism: if every customer accepts the lookup price instead of their real on-road price, "
              f"ROC-AUC is {np.mean(ev['lookup']):.4f} vs {np.mean(ev['base']):.4f} with the true price "
              f"(Δ {np.mean(ev['lookup']) - np.mean(ev['base']):+.4f}); the 'accept or correct' price step closes that gap.",
              "", "## Features derived, not asked", "",
              "| Feature | Derived from | How |", "|---|---|---|",
              "| Make_Code, Product_Code, Model_Variant | vehicle model | exact lookup (each model maps to one code, purity 100%) |",
              "| engine_cc, brake_type, is_bs6, is_electric | vehicle model | parsed from the model name |",
              "| vehicle price | vehicle model | median Loan_Amount / LTV per model (`models/vehicle_lookup.csv`), customer can correct |",
              "| Loan_Amount, LTV | price + down payment | loan = price − down payment; LTV = loan / price × 100 |",
              f"| loan_to_income, EMI, EMI_to_income | loan + salary | EMI at {EMI_RATE_PA:.0%} p.a. reducing, {EMI_TENURE_M} months (assumption) |",
              "| Final_Tier, tier_rank | pincode | `models/pincode_tier_lookup.csv`; unseen -> 3-digit area -> overall mode |",
              f"| pincode encoding | pincode | {PIN_LABELS[enc]} (chosen by CV below) |", "",
              "## Pincode encoding (all 9 questions, 5-fold CV)", "",
              "| Encoding | ROC-AUC mean | SD | PR-AUC | Chosen |", "|---|---|---|---|---|"]
    for r in pin_df.itertuples():
        lines.append(f"| {r.description} | {r.auc_mean:.4f} | {r.auc_sd:.4f} | {r.pr_mean:.4f} | {'**yes**' if r.chosen else ''} |")
    lines += ["", "Rule: highest mean ROC-AUC, unless a simpler encoding is within 1 fold-SD. Target encodings are "
              "cross-fitted (`TargetEncoder`, 5 inner folds) inside each outer fold, so no row sees its own label.",
              "", "## Forward selection (question added at each step)", "",
              "| k | Added | ROC-AUC mean | SD | PR-AUC | % of full |", "|---|---|---|---|---|---|"]
    for r in steps.itertuples():
        lines.append(f"| {r.k} | {r.candidate} | {r.auc_mean:.4f} | {r.auc_sd:.4f} | {r.pr_mean:.4f} | "
                     f"{100 * r.auc_mean / full['auc_mean']:.2f}% |")
    perm_m = {q: np.mean(v) for q, v in ev["perm"].items()}
    lines += ["", "## Importance check of the chosen questions", "",
              "| Question | SHAP share | Permutation ROC-AUC drop (mean ± SD) |", "|---|---|---|"]
    for q in shap_q.index:
        lines.append(f"| {q} | {100 * shap_q[q] / shap_q.sum():.1f}% | {perm_m[q]:.4f} ± {np.std(ev['perm'][q], ddof=1):.4f} |")

    # Dropped fields with numbers
    single = ranking.set_index("field")
    nxt = trials[trials.k == len(chosen) + 1].set_index("candidate") if len(chosen) < len(CANDIDATES) else pd.DataFrame()
    lines += ["", "## Dropped fields", "",
              f"ΔAUC = ROC-AUC change when the question is added to the chosen {len(chosen)} "
              f"(fold SD ≈ {chosen_res['auc_sd']:.4f}; smaller changes are noise).", "",
              "| Field | Single-field CV AUC (Day 3) | IV (Day 3) | ΔAUC if added | Reason |", "|---|---|---|---|---|"]
    reasons = {"employment": "no gain beyond the chosen questions", "qualification": "no gain beyond the chosen questions",
               "residence": "no gain beyond the chosen questions; almost no signal on its own",
               "salary": "no gain beyond the chosen questions", "age": "no gain beyond the chosen questions",
               "past_loans": "no gain beyond the chosen questions", "pincode": "no gain beyond the chosen questions"}
    for q in [c for c in CANDIDATES if c not in chosen]:
        f = QUESTIONS[q]["raw"][0]
        d = nxt.loc[q, "auc_mean"] - chosen_res["auc_mean"] if q in nxt.index else np.nan
        lines.append(f"| {f} | {single.loc[f, 'cv_auc']:.4f} | {single.loc[f, 'iv']:.4f} | {d:+.4f} | {reasons.get(q, '')} |")
    dg = extra["chosen_gender"]["auc_mean"] - chosen_res["auc_mean"]
    lines.append(f"| Gender | {single.loc['Gender', 'cv_auc']:.4f} | {single.loc['Gender', 'iv']:.4f} | {dg:+.4f} | "
                 f"protected attribute, no signal; full model with vs without Gender {full_gender['auc_mean']:.4f} vs "
                 f"{full['auc_mean']:.4f} |")
    for f in ["Make_Code", "Product_Code", "Model_Variant"]:
        lines.append(f"| {f} (as a question) | {single.loc[f, 'cv_auc']:.4f} | {single.loc[f, 'iv']:.4f} | 0 (derived) | "
                     "derived exactly from the vehicle model; Cramér's V with it 0.95-1.00 (Day 3) |")
    lines.append(f"| Final_Tier (as a question) | {single.loc['Final_Tier', 'cv_auc']:.4f} | {single.loc['Final_Tier', 'iv']:.4f} | "
                 "0 (derived) | each pincode maps to exactly one tier |")
    (REPORTS / "questions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    extra["X_s"] = X_s
    extra["asked"] = asked


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    """Run every Day 4 step and write the reports."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fresh", action="store_true", help="recompute forward selection instead of using the cache")
    ap.add_argument("--quick", action="store_true", help="smoke run on a 15k-row sample (outputs not final)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")         # Windows console: '±', 'Δ', '₹'
    set_theme()

    X, y, _ = prepare_training_data(read_raw_csv())
    X, y = train_part(X, y)
    if args.quick:
        X = X.sample(15_000, random_state=RANDOM_STATE)
        y = y.loc[X.index]
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    say(f"Day 4 run {date.today().isoformat()} | train part {len(X):,} rows, {int(y.sum()):,} declined "
        f"({100 * y.mean():.2f}%) | pseudo-test untouched{' | QUICK' if args.quick else ''}")

    # 1. Lookups (no labels used) -> models/
    lk = build_lookups(DataCleaner().fit(X).transform(X))
    paths = save_lookups(lk, source=f"train part of data/split_ids.json ({len(X):,} rows)")
    say(f"Lookups: {len(lk['vehicle'])} models (overall price {lk['overall_price']:,.0f}), "
        f"{len(lk['pin_tier']):,} pincodes, {len(lk['pin3_tier'])} 3-digit areas -> {[p.name for p in paths]}")

    # 2. Pincode encoding
    say("Pincode encoding comparison (all 9 questions):")
    pin_df, enc = compare_pincode(X, y)
    pin_df.to_csv(REPORTS / "pincode_encoding.csv", index=False)
    say(f"  chosen: {enc} ({PIN_LABELS[enc]})")
    full = pin_df.set_index("encoding").loc[enc].to_dict()

    # 3. Forward selection (cached)
    cache = REPORTS / "forward_selection_all.csv"
    if cache.exists() and not args.fresh and not args.quick and \
            pd.read_csv(cache).get("encoding", pd.Series([None])).iloc[0] == enc:
        trials = pd.read_csv(cache)
        say("Forward selection: loaded from cache", cache.name)
    else:
        say("Forward selection over questions:")
        trials = forward_select(X, y, enc).assign(encoding=enc)
        if not args.quick:
            trials.to_csv(cache, index=False)
    steps = trials[trials.chosen.astype(bool)].sort_values("k").reset_index(drop=True)
    steps[["k", "candidate", "questions", "auc_mean", "auc_sd", "pr_mean", "pr_sd"]].to_csv(
        REPORTS / "forward_selection.csv", index=False)
    full_steps = steps.iloc[-1]
    say(f"Full model (all 9) from compare_pincode {full['auc_mean']:.4f}; last forward step {full_steps.auc_mean:.4f}")

    thr = TARGET_SHARE * full["auc_mean"]
    k_min = int(steps.loc[steps.auc_mean >= thr, "k"].min())
    # Robust rule: the mean minus one standard error (SD / sqrt(5 folds)) must clear the 99% line, so a
    # question set is not chosen on a margin smaller than the fold-to-fold noise.
    se = steps.auc_sd / np.sqrt(FOLDS.get_n_splits())
    robust = steps.auc_mean - se >= thr
    k_star = int(steps.loc[robust, "k"].min()) if robust.any() else k_min
    chosen = steps.loc[steps.k <= k_star, "candidate"].tolist()
    extra = {"n_train": len(X), "k_min": k_min}
    say(f"99% line {thr:.4f}: smallest k with mean above it = {k_min}; smallest k with mean - 1 SE above it = "
        f"{k_star} -> k* = {k_star}")
    if "age" not in chosen:                 # the chatbot must check the 18-60 policy, so Age is always asked
        chosen.append("age")
        extra["policy_note"] = (" Age is added as the policy gate (18-60) even though the curve does not need it; "
                                "its ROC-AUC effect is shown below.")
    chosen_res = cv_eval(X, y, chosen, enc)
    say(f"Chosen k*={k_star}: {chosen} -> ROC-AUC {chosen_res['auc_mean']:.4f} ± {chosen_res['auc_sd']:.4f}, "
        f"PR-AUC {chosen_res['pr_mean']:.4f}; {100 * chosen_res['auc_mean'] / full['auc_mean']:.2f}% of full "
        f"{full['auc_mean']:.4f} (99% line {thr:.4f})")
    full_gender = cv_eval(X, y, CANDIDATES + ["gender"], enc)
    extra["chosen_gender"] = cv_eval(X, y, chosen + ["gender"], enc)
    say(f"Gender: full {full['auc_mean']:.4f} vs full+Gender {full_gender['auc_mean']:.4f}; chosen+Gender "
        f"{extra['chosen_gender']['auc_mean']:.4f}")

    # 4. Realism, permutation, SHAP
    ev = evaluate_chosen(X, y, chosen, enc)
    say(f"Realism: true price {np.mean(ev['base']):.4f} vs lookup price {np.mean(ev['lookup']):.4f} "
        f"(Δ {np.mean(ev['lookup']) - np.mean(ev['base']):+.4f})")
    shap_q, method = shap_by_question(X, y, chosen, enc)
    say(f"SHAP ({method}) share by question:",
        ", ".join(f"{q} {100 * v / shap_q.sum():.1f}%" for q, v in shap_q.items()))
    say("Permutation ROC-AUC drop:", ", ".join(f"{q} {np.mean(v):.4f}±{np.std(v, ddof=1):.4f}"
                                                for q, v in sorted(ev["perm"].items(), key=lambda kv: -np.mean(kv[1]))))
    pd.DataFrame({"shap_mean_abs": shap_q, "shap_share_pct": 100 * shap_q / shap_q.sum(),
                  "perm_auc_drop_mean": {q: np.mean(v) for q, v in ev["perm"].items()},
                  "perm_auc_drop_sd": {q: np.std(v, ddof=1) for q, v in ev["perm"].items()}}).to_csv(
        REPORTS / "question_importance.csv")

    # 5. Figures + report
    plot_auc_vs_questions(steps, full, k_star)
    plot_importance(shap_q, ev["perm"], method)
    ranking = pd.read_csv(REPORTS / "field_ranking.csv")
    write_questions_md(chosen, k_star, full, full_gender, chosen_res, steps, trials, pin_df, enc, ev, shap_q, extra,
                       ranking)
    say(f"Questions asked (chat order): {extra['asked']} | X = {extra['X_s']} s")
    say("Wrote reports/questions.md, pincode_encoding.csv, forward_selection(_all).csv, question_importance.csv, "
        "figures 15-16")
    if not args.quick:
        (REPORTS / "day04_run_output.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
