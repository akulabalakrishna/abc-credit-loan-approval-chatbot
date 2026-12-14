# ABC Credit Loan Approval Chatbot

The local chatbot collects a short set of answers and gives an in-principle two-wheeler loan decision. The released app uses frozen LightGBM, hard eligibility rules and a separate affordability verification flag.

## Data and model selection

The supplied CSV contains 108,423 rows. Cleaning removes one blank trailing row and 13 exact duplicates, leaving 108,409 labelled applications and 5,698 historical declines. The pipeline standardizes numeric text and category spellings, learns numeric fill values and capping bounds, and handles missing and rare categories. It preserves ages outside 18–60 for model learning. The website enforces that age limit before model scoring.

**Fields kept and why.** Forward selection (5-fold CV on the 80% train part) kept five questions. They reach ROC AUC 0.7681, which is 99.67% of the 0.7706 reached with all nine allowed questions. Employment and salary are asked only for the affordability policy and never enter the model. Gender is excluded for fairness and showed no effect (5.25% of men vs 5.29% of women declined). ID is a reference only.

| Field | Use | Single-field AUC | Cumulative share of 9-question AUC | SHAP share |
|---|---|---|---|---|
| Down payment (gives Loan_Amount and LTV) | Model | 0.732 | 89.33% | 49.1% |
| Vehicle model (gives make, variant, product) | Model | 0.564 | 96.28% | 14.3% |
| Pincode (gives 3-digit area and tier) | Model | 0.650 | 98.52% | 25.2% |
| Age (also the 18-60 policy check) | Model | 0.541 | 99.16% | 6.3% |
| Active loans | Model | 0.549 | 99.67% | 5.1% |
| Employment type | Policy only (affordability) | 0.514 | +0.02% if added | - |
| Net salary | Policy only (affordability) | 0.522 | +0.12% if added | - |
| Qualifications | Not asked | 0.525 | - | - |
| Resident type | Not asked | 0.503 | - | - |
| Gender (fairness) | Not asked | 0.501 | - | - |

**Data issues and fixes.** The full table is in data_issues.md. src/data_issues_check.py recomputes every count from the raw CSV.

| Issue | Count | Fix |
|---|---|---|
| Class imbalance | 5,698 of 108,422 declined (5.26%) | Stratified CV; ROC AUC, PR AUC and recall instead of accuracy |
| Blank last row; exact duplicates ignoring ID | 1; 13 | Dropped before the split |
| Same features, opposite labels | 3 groups, 8 rows | Kept as genuine label noise |
| Blank Age (text column); ages 61-69 | 19; 1,105 | Coerced and imputed; kept for learning, declined by policy |
| Net_salary = 0; LTV = 0 | 626; 65 | Treated as missing with an indicator |
| Salary outlier | max INR 980,000 | Capped at percentiles learned in each fit |
| '125 CC DISC' vs '125CC DISC' | 4,852 vs 3,337 | Spelling normalised |
| Rare levels NONEARNMEM, SCOOTY, '165 CC' | 8, 9, 1 | Levels under 30 rows and unseen levels become OTHER |
| Pincode cardinality; tiers per pincode | 13,999 unique; max 1 | 3-digit area category; tier from lookup |

The LightGBM fit uses original supplied rows and no resampling or extra calibration. The fitted pipeline handles preprocessing alongside the estimator. The website loads the full-data fit and keeps applicant-facing wording separate from credit scoring.

## Saved internal holdout evaluation

The 80% fit was evaluated on 21,682 internal holdout rows. The separate full-data fit runs the website.

| Metric | LightGBM at 0.07 | Approve-all |
|---|---|---|
| Accuracy | 77.0% | 94.7% |
| Declined precision | 13.3% | Undefined |
| Declined recall | 61.1% | 0.0% |
| Declined F1 | 0.219 | 0.000 |

| Model and historical label | Predicted Approve | Predicted Decline |
|---|---|---|
| LightGBM · Approved | 16,000 | 4,542 |
| LightGBM · Declined | 443 | 697 |
| Approve-all · Approved | 20,542 | 0 |
| Approve-all · Declined | 1,140 | 0 |

The cutoff caught 697 of 1,140 historical declines, giving 61.1% Declined recall. It incorrectly declined 4,542 historical approvals. The 697 correct declines among 5,239 predicted declines give 13.3% Declined precision. This cutoff met the internal 60% recall target. Approve-all predicted zero declines, so its Declined precision is undefined. LightGBM ROC AUC was 0.7836 and PR AUC was 0.1843. Examiner benchmarks and official results are pending. Historical labels record underwriting decisions.

### Benchmark: why accuracy misleads

With only 5.26% of applications declined, approve-all is 94.7% accurate yet catches none of the 1,140 risky applicants. Accuracy rewards agreeing with the majority, so we optimise ROC AUC, PR AUC and Declined recall. Our PR AUC of 0.184 is 3.5x the random baseline of 0.053. Balanced accuracy and MCC, which do not reward the majority class, also favour the model.

| Method | Accuracy | Balanced acc. | ROC AUC | PR AUC | Declined precision | Declined recall | MCC |
|---|---|---|---|---|---|---|---|
| Approve everyone | 94.7% | 50.0% | - | - | 0.0% | 0.0% | 0.000 |
| Dummy prior (constant p = 0.0526) | 94.7% | 50.0% | 0.500 | 0.053 | 0.0% | 0.0% | 0.000 |
| Logistic regression, same 5 questions | 77.0% | 69.7% | 0.780* | 0.169* | 13.4% | 61.4% | 0.205 |
| LightGBM (ours), t = 0.07 | 77.0% | 69.5% | 0.784 | 0.184 | 13.3% | 61.1% | 0.203 |

*Logistic regression declines the same share as LightGBM. Its row-level scores were not saved, so its AUCs (marked with an asterisk) are 5-fold CV values. Logistic regression ties LightGBM at this cut-off; LightGBM was kept for its higher CV PR AUC (0.173 vs 0.169) and native handling of unseen categories. Source: accuracy_benchmark.md.*

**Meeting the benchmark guideline.** The brief does not define the benchmark, so the table compares every saved benchmark on accuracy, precision and recall together. Rate-matched benchmarks decline the same 24.2% share as our model.

| Benchmark | Accuracy (bench vs ours) | Precision (bench vs ours) | Recall (bench vs ours) | Above on all three? |
|---|---|---|---|---|
| Approve everyone | 94.74% vs 77.01% | undefined (no declines) vs 13.3% | 0.0% vs 61.1% | Precision and recall yes; accuracy no (unreachable, see below) |
| Random declines, same rate (mean of 100) | 73.12% vs 77.01% | 5.3% vs 13.3% | 24.2% vs 61.1% | Yes |
| LTV-only rule, same rate | 76.22% vs 77.01% | 11.7% vs 13.3% | 53.7% vs 61.1% | Yes |
| Logistic regression, same 5 questions, same rate | 77.04% vs 77.01% | 13.4% vs 13.3% | 61.4% vs 61.1% | Tie (within 0.3 points on each) |

With the frozen model, approve-all accuracy cannot be beaten at any threshold. Accuracy-optimal rules decline only when the decline probability exceeds 0.5. The highest holdout probability is 0.472, and 0 of 21,682 applicants reach 0.5. Even the riskiest 1% were declined only 35.9% of the time. On the out-of-fold predictions, 0 thresholds beat approve-all accuracy. We therefore meet the guideline against rate-matched benchmarks and use balanced accuracy and MCC against approve-all.

**Accuracy push with a challenger (accuracy_push.md).** Four challengers without class weights and without Gender were tuned on out-of-fold log-loss: LightGBM on 14 fields, LightGBM with cross-fitted target encoding, CatBoost, and the average of the best two. The average was fixed as the best challenger, and its accuracy threshold t = 0.505 was chosen on out-of-fold predictions before a single holdout scoring. It reaches 94.756% accuracy (20,545 correct) against 94.742% for approve-all (20,542). Approve-all accuracy is therefore beaten by 3 rows, but not significantly (McNemar p = 0.375; 95% bootstrap interval of the difference -0.005 to +0.032 points). This accuracy mode declines only 5 applicants, so Declined recall falls to 0.4%. The challenger's holdout ROC AUC (0.7909) and PR AUC (0.1931) beat the frozen model, so it is saved in models/challenger and can be selected with `src/predict.py --model challenger --mode accuracy`. The website keeps the frozen model at 0.07 because accuracy mode gives up the risk screen, and the challenger's own risk threshold reaches only 59.1% recall on the holdout.

Raising the threshold buys accuracy only by giving up recall. Costs are INR per application, with a missed decline costing 5 or 13 times a lost good customer.

| t | Accuracy | Declined precision | Declined recall | Approval rate | Cost 5:1 | Cost 13:1 |
|---|---|---|---|---|---|---|
| 0.07 | 77.0% | 13.3% | 61.1% | 75.8% | 673 | 1,027 |
| 0.10 | 84.7% | 16.5% | 47.0% | 85.0% | 571 | 1,053 |
| 0.15 | 90.5% | 21.0% | 29.2% | 92.7% | 527 | 1,170 |
| 0.18 | 92.3% | 24.6% | 22.1% | 95.3% | 520 | 1,228 |
| 0.25 | 94.1% | 31.2% | 10.3% | 98.3% | 535 | 1,351 |
| 0.50 | 94.7% | 0.0% | 0.0% | 100.0% | 568 | 1,477 |

**Precision trade-off.** Per 10,000 applications, t = 0.07 catches 321 of 526 risky applicants and declines 2,095 good ones, or 6.5 for each risky applicant caught. Precision of 13.3% is 2.5x the base rate. Approve-all is cheaper under 5:1 costs. The model is cheaper at 13:1, where t = 0.07 is cost-optimal. The threshold is set by a recall policy of at least 60%, not by a 5:1 cost optimum. For deployment we recommend three bands: approve below 0.07; manual review from 0.07 to 0.1031 (992 applications per 10,000); decline above that. The decline band alone has 17.0% precision. The submitted website keeps the binary rule (precision_tradeoff.md).

## Applicant flow and audit

One question is active at a time. The summary lets the applicant edit answers before submitting. The app approves below 0.07 and declines at or above 0.07, subject to hard eligibility rules. The amber panel lists verification requirements separately from the green approval or red decline result. Both outcomes provide next steps.

SQLite stores masked raw inputs, answers, model features, scores, decisions and timings. A failed audit write pauses the application for retry. The protected Admin screen shows masked sessions and the saved internal evaluation. Optional contact details are stored as salted one-way hashes.

## Three supplied-record walkthroughs

All three historical labels are APPROVED. These deliberately selected records illustrate distinct website behavior. The displayed price and down payment in the walkthrough are reconstructed from loan amount and LTV. Price equals loan amount divided by the LTV fraction. Down payment equals price minus loan amount. The original source values are loaded privately and case aliases replace applicant IDs.

| Case alias | Website decision | Declined probability | Verification |
|---|---|---|---|
| Approve | Approve | 0.018585 | Clear |
| Decline | Decline | 0.176542 | Clear |
| Approve with verification | Approve | 0.044492 | Required |

The edit walkthrough re-enters the same reconstructed price and retains the other answers, including the down payment. The verification case flags lack of independent income. The three probabilities, decisions and verification flags match the pre-change baseline within an absolute probability tolerance of 1e-12.

The file contains genuine ages above 60. It has no qualifying source rows for over-limit loans, LTV above 100% or a fully funded purchase. It also lacks contact details and a second verified quote. See coverage_gaps.md for evidence limits.

## Local latency and completion targets

| Browser condition | Runs | Median s | Range s | Above 2 s |
|---|---|---|---|---|
| Earlier standard checks | 30 | 0.279 | 0.261–1.743 | 0 |
| Workspace before release fix | 18 | 0.303 | 0.212–2.228 | 1 |
| Workspace with watcher off | 18 | 0.279 | 0.179–0.375 | 0 |
| Clean ZIP with pytest before fix | 18 | 0.336 | 0.311–2.443 | 2 |
| Clean ZIP with pytest and watcher off | 18 | 0.311 | 0.263–0.412 | 0 |

Chrome measured Submit to the first rendered frame containing the decision, next steps and expected verification panel. Both viewport sizes were tested with all three supplied cases. With automatic source watching, a first result took 2.962 s after the audit finished at 0.236 s and the app queued the next steps at 0.258 s. A separate timeout captured Streamlit's source watcher blocking the server event loop. With source watching disabled, the first-submit median fell from 1.912 to 0.296 s in the workspace and from 2.112 to 0.328 s alongside pytest. All 36 revised replays met two seconds.

The earlier history-rendering trial had the same pass count as its baseline. The watcher change preserved the frozen probabilities, decisions and verification flags in all supplied browser cases. See browser_timing_method.md for first and later results, scoring and audit timings, and every observation above two seconds.

| Target | Chosen value | Evidence | Status |
|---|---|---|---|
| X, time to complete | 120 s (2 minutes) | Estimated 102 s: 52 s for 5 model questions, 20 s for 2 affordability questions, 30 s overhead | Human sample pending (n = 0) |
| Y, Submit to decision | 2 s | Final browser smoke median 262.5 ms (6/6 under 2 s); released build 36/36 under 2 s | Met in automated browser runs |

X = 2 minutes leaves 18 s of slack over the estimate. Asking employment and salary as model inputs would add 0.14% of ROC AUC, so they serve policy only. Y = 2 s feels immediate at a dealership counter and sits well above the measured median. Five first-time participants, including narrow-screen sessions, will replace the X estimate (user_timing.md).

## Reproduction and official prediction status

Run the application from the release folder with the explicit Python 3.11 environment in the README. The default reproduction workflow verifies the frozen release. Explicit fits use the supplied data, saved split, fixed parameters and independent output directories. Verification covers tests, scenario parity, the archive manifest, private-file exclusions, dependency consistency and local startup from a clean extraction.

Official scoring requires the reserved test CSV and exact output specification or confirmation of private examiner scoring. Benchmark criteria and ground-truth labels or examiner scores are needed to report official performance. The bundled CSV contains internal holdout predictions.
