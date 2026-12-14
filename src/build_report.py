"""Build the examiner report from frozen evaluation and observed release evidence."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_comparison():
    """Align saved predictions and labels on the frozen internal split."""
    split = load(ROOT / "data/split_ids.json")
    labels = pd.read_csv(ROOT / "data/training_data.csv", dtype={"ID": str}, usecols=["ID", "Decision"])
    labels = labels.dropna(subset=["ID"]).drop_duplicates().rename(columns={"Decision": "actual"})
    preds = pd.read_csv(ROOT / "data/predictions_pseudo_test.csv", dtype={"ID": str})
    if len(preds) != split["n_test"] or set(preds["ID"]) != set(map(str, split["test_ids"])):
        raise ValueError("Saved predictions do not cover the frozen internal split")
    aligned = preds.merge(labels, on="ID", validate="one_to_one", how="left")
    classes = ["APPROVED", "DECLINED"]
    aligned["actual"] = aligned["actual"].str.strip().str.upper()
    if not aligned["actual"].isin(classes).all() or not aligned["Decision"].isin(classes).all():
        raise ValueError("Invalid or missing label in the frozen internal split")
    counts = pd.crosstab(aligned["actual"], aligned["Decision"]).reindex(
        index=classes, columns=classes, fill_value=0
    )
    tn, fp, fn, tp = counts.to_numpy().ravel()
    if fn + tp != split["declined_test"]:
        raise ValueError("Declined count does not match the frozen split")
    n = len(aligned)
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "approved": tn + fp, "declined": fn + tp,
        "accuracy": (tn + tp) / n, "baseline_accuracy": (tn + fp) / n,
        "precision": tp / (tp + fp), "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def pct(x):
    return f"{100 * x:.1f}%"


def fields_table(reports):
    """Kept / policy-only / dropped fields with saved CV evidence (questions.py and eda.py outputs)."""
    fs = pd.read_csv(reports / "forward_selection.csv").set_index("candidate")
    imp = pd.read_csv(reports / "question_importance.csv", index_col=0)
    single = pd.read_csv(reports / "field_ranking.csv").set_index("field")["cv_auc"]
    full = fs["auc_mean"].iloc[-1]
    kept = [("down_payment", "Down payment (gives Loan_Amount and LTV)", "LTV"),
            ("vehicle", "Vehicle model (gives make, variant, product)", "Model_Description"),
            ("pincode", "Pincode (gives 3-digit area and tier)", "Pincode"),
            ("age", "Age (also the 18-60 policy check)", "Age"),
            ("past_loans", "Active loans", "PAST_LOANS_ACTIVE")]
    rows = [f"| {label} | Model | {single[field]:.3f} | {fs.loc[key, 'auc_mean'] / full:.2%} | "
            f"{imp.loc[key, 'shap_share_pct']:.1f}% |" for key, label, field in kept]
    rows += [f"| {label} | Policy only (affordability) | {single[field]:.3f} | "
             f"+{(fs.loc[key, 'auc_mean'] - fs.loc[prev, 'auc_mean']) / full:.2%} if added | - |"
             for key, prev, label, field in [("employment", "past_loans", "Employment type", "Employment_Type"),
                                             ("salary", "employment", "Net salary", "Net_salary")]]
    rows += [f"| {label} | Not asked | {single[field]:.3f} | - | - |"
             for label, field in [("Qualifications", "Qualifications"), ("Resident type", "Resident_Type"),
                                  ("Gender (fairness)", "Gender")]]
    gain_6_7 = (fs.loc["salary", "auc_mean"] - fs.loc["past_loans", "auc_mean"]) / full
    return full, fs.loc["past_loans", "auc_mean"], gain_6_7, "\n".join(rows)


def timing_row(label, summary):
    return (
        f"| {label} | {summary['count']} | {summary['median_ms'] / 1000:.3f} | "
        f"{summary['min_ms'] / 1000:.3f}–{summary['max_ms'] / 1000:.3f} | "
        f"{summary['over_2000_ms']} |"
    )


def main():
    reports = ROOT / "reports"
    meta = load(ROOT / "models/metadata.json")
    evaluation = meta["evaluated_model"]["pseudo_test"]
    scenarios = load(reports / "scenarios.json")
    browser = load(reports / "browser_verification.json")
    benchmark = benchmark_comparison()
    acc = load(reports / "accuracy_benchmark.json")
    push = load(reports / "accuracy_push.json")
    p_best = next(r for r in push["table"] if r["key"] == push["best_challenger"] and "t_acc" in r["label"])
    p_risk = push["table"][-1]
    p_n, p_aa = push["pseudo_test_rows"], push["approve_all_accuracy"]
    p_gain = round(p_best["accuracy"] * p_n) - round(p_aa * p_n)
    audit = load(ROOT / "submission/final_audit.json")
    smoke = audit["final_smoke_browser"]
    released = audit["released_browser_within_2000_ms"]
    sys.path.insert(0, str(ROOT / "src"))
    import data_issues_check
    facts = data_issues_check.facts(data_issues_check.load())
    full_auc, five_auc, gain_6_7, field_rows = fields_table(reports)
    base_rows = "\n".join(
        f"| {b['method'].replace('**', '').replace(' (saved counts)', '')} | {pct(b['accuracy'])} | "
        f"{pct(b['balanced_accuracy'])} | "
        f"{'-' if b['roc_auc'] is None else format(b['roc_auc'], '.3f')}{'*' if 'CV' in b['auc_source'] else ''} | "
        f"{'-' if b['pr_auc'] is None else format(b['pr_auc'], '.3f')}{'*' if 'CV' in b['auc_source'] else ''} | "
        f"{pct(b['precision'])} | {pct(b['recall'])} | {b['mcc']:.3f} |" for b in acc["baselines"])
    sweep_rows = "\n".join(
        f"| {t['threshold']:.2f} | {pct(t['accuracy'])} | {pct(t['precision'])} | {pct(t['recall'])} | "
        f"{pct(t['approval_rate'])} | {t['cost5']:,.0f} | {t['cost13']:,.0f} |" for t in acc["sweep"])
    k = 10_000 / acc["n"]
    s7 = acc["sweep"][0]
    bd = acc["bands"]
    rc = acc["reachability"]
    comp_rows = "\n".join(f"| {c['benchmark']} | {c['acc']} | {c['prec']} | {c['rec']} | {c['verdict'].replace('**', '').replace('section 5', 'see below')} |"
                           for c in acc["compliance"])
    within = sum(int(v.split("/")[0]) for v in (released["workspace"], released["clean_zip_with_pytest"]))
    total = sum(int(v.split("/")[1]) for v in (released["workspace"], released["clean_zip_with_pytest"]))
    timing = browser["submit_to_visible_result"]
    previous = {**timing, "over_2000_ms": timing["count"] - timing["within_target"]}
    profile = load(reports / "browser_timing_profile.json")
    before = profile["before"]["summaries"]
    watcher = load(reports / "browser_watcher_validation.json")
    after = watcher["watcher_disabled"]["summaries"]
    names = {
        "approve": "Approve",
        "decline": "Decline",
        "approve_with_verification": "Approve with verification",
    }
    cases = "\n".join(
        f"| {names[case['case']]} | {case['decision'].title()} | {case['probability']:.6f} | "
        f"{'Required' if case['verification_required'] else 'Clear'} |"
        for case in scenarios["cases"]
    )
    text = f"""# ABC Credit Loan Approval Chatbot

The local chatbot collects a short set of answers and gives an in-principle two-wheeler loan decision. The released app uses frozen LightGBM, hard eligibility rules and a separate affordability verification flag.

## Data and model selection

The supplied CSV contains 108,423 rows. Cleaning removes one blank trailing row and 13 exact duplicates, leaving 108,409 labelled applications and 5,698 historical declines. The pipeline standardizes numeric text and category spellings, learns numeric fill values and capping bounds, and handles missing and rare categories. It preserves ages outside 18–60 for model learning. The website enforces that age limit before model scoring.

**Fields kept and why.** Forward selection (5-fold CV on the 80% train part) kept five questions. They reach ROC AUC {five_auc:.4f}, which is {five_auc / full_auc:.2%} of the {full_auc:.4f} reached with all nine allowed questions. Employment and salary are asked only for the affordability policy and never enter the model. Gender is excluded for fairness and showed no effect ({100 * facts['gender_decline_rate']['Male']:.2f}% of men vs {100 * facts['gender_decline_rate']['Female']:.2f}% of women declined). ID is a reference only.

| Field | Use | Single-field AUC | Cumulative share of 9-question AUC | SHAP share |
|---|---|---|---|---|
{field_rows}

**Data issues and fixes.** The full table is in data_issues.md. src/data_issues_check.py recomputes every count from the raw CSV.

| Issue | Count | Fix |
|---|---|---|
| Class imbalance | {facts['declined']:,} of {facts['labelled_rows']:,} declined ({100 * facts['decline_rate']:.2f}%) | Stratified CV; ROC AUC, PR AUC and recall instead of accuracy |
| Blank last row; exact duplicates ignoring ID | {facts['fully_blank_rows']}; {facts['duplicates_ignoring_id']} | Dropped before the split |
| Same features, opposite labels | {facts['conflict_groups']} groups, {facts['conflict_rows']} rows | Kept as genuine label noise |
| Blank Age (text column); ages 61-69 | {facts['age_blank']}; {facts['age_61_69']:,} | Coerced and imputed; kept for learning, declined by policy |
| Net_salary = 0; LTV = 0 | {facts['salary_zero']}; {facts['ltv_zero']} | Treated as missing with an indicator |
| Salary outlier | max INR {facts['salary_max']:,.0f} | Capped at percentiles learned in each fit |
| '125 CC DISC' vs '125CC DISC' | {facts['variant_125_spaced']:,} vs {facts['variant_125_joined']:,} | Spelling normalised |
| Rare levels NONEARNMEM, SCOOTY, '165 CC' | {facts['nonearnmem']}, {facts['scooty_make']}, {facts['variant_165cc']} | Levels under 30 rows and unseen levels become OTHER |
| Pincode cardinality; tiers per pincode | {facts['pincode_unique']:,} unique; max {facts['max_tiers_per_pincode']} | 3-digit area category; tier from lookup |

The LightGBM fit uses original supplied rows and no resampling or extra calibration. The fitted pipeline handles preprocessing alongside the estimator. The website loads the full-data fit and keeps applicant-facing wording separate from credit scoring.

## Saved internal holdout evaluation

The 80% fit was evaluated on {evaluation['n']:,} internal holdout rows. The separate full-data fit runs the website.

| Metric | LightGBM at 0.07 | Approve-all |
|---|---|---|
| Accuracy | {benchmark['accuracy']:.1%} | {benchmark['baseline_accuracy']:.1%} |
| Declined precision | {benchmark['precision']:.1%} | Undefined |
| Declined recall | {benchmark['recall']:.1%} | 0.0% |
| Declined F1 | {benchmark['f1']:.3f} | 0.000 |

| Model and historical label | Predicted Approve | Predicted Decline |
|---|---|---|
| LightGBM · Approved | {benchmark['tn']:,} | {benchmark['fp']:,} |
| LightGBM · Declined | {benchmark['fn']:,} | {benchmark['tp']:,} |
| Approve-all · Approved | {benchmark['approved']:,} | 0 |
| Approve-all · Declined | {benchmark['declined']:,} | 0 |

The cutoff caught {benchmark['tp']:,} of {benchmark['declined']:,} historical declines, giving {benchmark['recall']:.1%} Declined recall. It incorrectly declined {benchmark['fp']:,} historical approvals. The {benchmark['tp']:,} correct declines among {benchmark['tp'] + benchmark['fp']:,} predicted declines give {benchmark['precision']:.1%} Declined precision. This cutoff met the internal 60% recall target. Approve-all predicted zero declines, so its Declined precision is undefined. LightGBM ROC AUC was {evaluation['roc_auc']:.4f} and PR AUC was {evaluation['pr_auc']:.4f}. Examiner benchmarks and official results are pending. Historical labels record underwriting decisions.

### Benchmark: why accuracy misleads

With only {100 * acc['prevalence']:.2f}% of applications declined, approve-all is {pct(acc['baselines'][0]['accuracy'])} accurate yet catches none of the {acc['declined']:,} risky applicants. Accuracy rewards agreeing with the majority, so we optimise ROC AUC, PR AUC and Declined recall. Our PR AUC of {acc['pr_auc']:.3f} is {acc['pr_lift']:.1f}x the random baseline of {acc['prevalence']:.3f}. Balanced accuracy and MCC, which do not reward the majority class, also favour the model.

| Method | Accuracy | Balanced acc. | ROC AUC | PR AUC | Declined precision | Declined recall | MCC |
|---|---|---|---|---|---|---|---|
{base_rows}

*Logistic regression declines the same share as LightGBM. Its row-level scores were not saved, so its AUCs (marked with an asterisk) are 5-fold CV values. Logistic regression ties LightGBM at this cut-off; LightGBM was kept for its higher CV PR AUC ({meta['evaluated_model']['cv']['pr_auc_mean']:.3f} vs {acc['baselines'][2]['pr_auc']:.3f}) and native handling of unseen categories. Source: accuracy_benchmark.md.*

**Meeting the benchmark guideline.** The brief does not define the benchmark, so the table compares every saved benchmark on accuracy, precision and recall together. Rate-matched benchmarks decline the same 24.2% share as our model.

| Benchmark | Accuracy (bench vs ours) | Precision (bench vs ours) | Recall (bench vs ours) | Above on all three? |
|---|---|---|---|---|
{comp_rows}

With the frozen model, approve-all accuracy cannot be beaten at any threshold. Accuracy-optimal rules decline only when the decline probability exceeds 0.5. The highest holdout probability is {rc['test_max_p']:.3f}, and {rc['test_n_ge_05']} of {acc['n']:,} applicants reach 0.5. Even the riskiest 1% were declined only {rc['test_top1']:.1%} of the time. On the out-of-fold predictions, {rc['oof_beating']} thresholds beat approve-all accuracy. We therefore meet the guideline against rate-matched benchmarks and use balanced accuracy and MCC against approve-all.

**Accuracy push with a challenger (accuracy_push.md).** Four challengers without class weights and without Gender were tuned on out-of-fold log-loss: LightGBM on 14 fields, LightGBM with cross-fitted target encoding, CatBoost, and the average of the best two. The average was fixed as the best challenger, and its accuracy threshold t = {p_best['t']:.3f} was chosen on out-of-fold predictions before a single holdout scoring. It reaches {100 * p_best['accuracy']:.3f}% accuracy ({round(p_best['accuracy'] * p_n):,} correct) against {100 * p_aa:.3f}% for approve-all ({round(p_aa * p_n):,}). Approve-all accuracy is therefore beaten by {p_gain} rows, but not significantly (McNemar p = {p_best['mcnemar']['p_value']:.3f}; 95% bootstrap interval of the difference {100 * p_best['diff_lo']:+.3f} to {100 * p_best['diff_hi']:+.3f} points). This accuracy mode declines only {p_best['n_declined_pred']} applicants, so Declined recall falls to {pct(p_best['recall'])}. The challenger's holdout ROC AUC ({p_best['roc_auc']:.4f}) and PR AUC ({p_best['pr_auc']:.4f}) beat the frozen model, so it is saved in models/challenger and can be selected with `src/predict.py --model challenger --mode accuracy`. The website keeps the frozen model at 0.07 because accuracy mode gives up the risk screen, and the challenger's own risk threshold reaches only {pct(p_risk['recall'])} recall on the holdout.

Raising the threshold buys accuracy only by giving up recall. Costs are INR per application, with a missed decline costing 5 or 13 times a lost good customer.

| t | Accuracy | Declined precision | Declined recall | Approval rate | Cost 5:1 | Cost 13:1 |
|---|---|---|---|---|---|---|
{sweep_rows}

**Precision trade-off.** Per 10,000 applications, t = 0.07 catches {k * s7['tp']:,.0f} of {k * acc['declined']:,.0f} risky applicants and declines {k * s7['fp']:,.0f} good ones, or {s7['fp'] / s7['tp']:.1f} for each risky applicant caught. Precision of {pct(s7['precision'])} is {s7['precision'] / acc['prevalence']:.1f}x the base rate. Approve-all is cheaper under 5:1 costs. The model is cheaper at 13:1, where t = 0.07 is cost-optimal. The threshold is set by a recall policy of at least 60%, not by a 5:1 cost optimum. For deployment we recommend three bands: approve below 0.07; manual review from 0.07 to {bd['decline_at_or_above']:.4f} ({k * bd['review']['n']:,.0f} applications per 10,000); decline above that. The decline band alone has {pct(bd['decline']['declined'] / bd['decline']['n'])} precision. The submitted website keeps the binary rule (precision_tradeoff.md).

## Applicant flow and audit

One question is active at a time. The summary lets the applicant edit answers before submitting. The app approves below 0.07 and declines at or above 0.07, subject to hard eligibility rules. The amber panel lists verification requirements separately from the green approval or red decline result. Both outcomes provide next steps.

SQLite stores masked raw inputs, answers, model features, scores, decisions and timings. A failed audit write pauses the application for retry. The protected Admin screen shows masked sessions and the saved internal evaluation. Optional contact details are stored as salted one-way hashes.

## Three supplied-record walkthroughs

All three historical labels are APPROVED. These deliberately selected records illustrate distinct website behavior. The displayed price and down payment in the walkthrough are reconstructed from loan amount and LTV. Price equals loan amount divided by the LTV fraction. Down payment equals price minus loan amount. The original source values are loaded privately and case aliases replace applicant IDs.

| Case alias | Website decision | Declined probability | Verification |
|---|---|---|---|
{cases}

The edit walkthrough re-enters the same reconstructed price and retains the other answers, including the down payment. The verification case flags lack of independent income. The three probabilities, decisions and verification flags match the pre-change baseline within an absolute probability tolerance of 1e-12.

The file contains genuine ages above 60. It has no qualifying source rows for over-limit loans, LTV above 100% or a fully funded purchase. It also lacks contact details and a second verified quote. See coverage_gaps.md for evidence limits.

## Local latency and completion targets

| Browser condition | Runs | Median s | Range s | Above 2 s |
|---|---|---|---|---|
{timing_row('Earlier standard checks', previous)}
{timing_row('Workspace before release fix', before['normal_workspace']['all']['submit_to_result_ms'])}
{timing_row('Workspace with watcher off', after['normal_workspace']['all']['submit_to_result_ms'])}
{timing_row('Clean ZIP with pytest before fix', before['clean_extraction_with_pytest']['all']['submit_to_result_ms'])}
{timing_row('Clean ZIP with pytest and watcher off', after['clean_extraction_with_pytest']['all']['submit_to_result_ms'])}

Chrome measured Submit to the first rendered frame containing the decision, next steps and expected verification panel. Both viewport sizes were tested with all three supplied cases. {watcher['report_note']}

The earlier history-rendering trial had the same pass count as its baseline. The watcher change preserved the frozen probabilities, decisions and verification flags in all supplied browser cases. See browser_timing_method.md for first and later results, scoring and audit timings, and every observation above two seconds.

| Target | Chosen value | Evidence | Status |
|---|---|---|---|
| X, time to complete | 120 s (2 minutes) | Estimated 102 s: 52 s for 5 model questions, 20 s for 2 affordability questions, 30 s overhead | Human sample pending (n = 0) |
| Y, Submit to decision | 2 s | Final browser smoke median {smoke['median_ms']:.1f} ms ({smoke['met_2000_ms']}/{smoke['count']} under 2 s); released build {within}/{total} under 2 s | Met in automated browser runs |

X = 2 minutes leaves 18 s of slack over the estimate. Asking employment and salary as model inputs would add {gain_6_7:.2%} of ROC AUC, so they serve policy only. Y = 2 s feels immediate at a dealership counter and sits well above the measured median. Five first-time participants, including narrow-screen sessions, will replace the X estimate (user_timing.md).

## Reproduction and official prediction status

Run the application from the release folder with the explicit Python 3.11 environment in the README. The default reproduction workflow verifies the frozen release. Explicit fits use the supplied data, saved split, fixed parameters and independent output directories. Verification covers tests, scenario parity, the archive manifest, private-file exclusions, dependency consistency and local startup from a clean extraction.

Official scoring requires the reserved test CSV and exact output specification or confirmation of private examiner scoring. Benchmark criteria and ground-truth labels or examiner scores are needed to report official performance. The bundled CSV contains internal holdout predictions.
"""
    (reports / "report_draft.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
