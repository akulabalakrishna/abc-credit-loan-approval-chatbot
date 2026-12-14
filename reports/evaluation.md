# Evaluation (Day 6, 2026-11-03)

## 1. Calibration (out-of-fold on the 80% train part)

| Method | Brier | Log-loss | ECE (pp) | Mean predicted | Observed | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| none (chosen) | 0.04651 | 0.1787 | 0.31 | 5.22% | 5.26% | 0.7831 | 0.1714 |
| sigmoid | 0.04651 | 0.1787 | 0.32 | 5.25% | 5.26% | 0.7831 | 0.1713 |
| isotonic | 0.04654 | 0.1789 | 0.08 | 5.26% | 5.26% | 0.7820 | 0.1686 |

Figure: `reports/figures/19_reliability.png`. Calibrators were fitted by CalibratedClassifierCV (5 inner folds, ensemble=False) inside each outer fold, so no probability was judged on rows its calibrator saw.

## 2. Pseudo-test set (scored once; model and threshold t = 0.070 frozen before scoring)

21,682 applications, 1,140 declined (5.26%).

| Metric | Pseudo-test | 95% bootstrap CI | Train-part CV (Day 5/6) |
|---|---|---|---|
| ROC-AUC | **0.7836** | 0.7709–0.7958 | 0.7831 |
| PR-AUC | **0.1843** | 0.1664–0.2051 | 0.1714 |
| Gini (2·AUC − 1) | 0.5673 | | 0.5663 |
| KS | 0.4302 | | |
| Brier | 0.04631 | | 0.04651 |
| ECE (pp) | 0.44 | | 0.31 |
| Mean predicted vs observed | 5.25% vs 5.26% | | |
| **DECLINED recall at t** | **61.1%** | 58.5–64.1% | 62.5% (target ≥ 60%) |
| Precision at t | 13.3% | | 13.5% |
| Approval rate at t | 75.8% | | 75.7% |

### Confusion matrix at t (rows = actual, columns = predicted)

| | Predicted APPROVED | Predicted DECLINED |
|---|---|---|
| Actual APPROVED | 16,000 | 4,542 |
| Actual DECLINED | 443 | 697 |

### Classification report at t

```
              precision    recall  f1-score   support

    APPROVED      0.973     0.779     0.865     20542
    DECLINED      0.133     0.611     0.219      1140

    accuracy                          0.770     21682
   macro avg      0.553     0.695     0.542     21682
weighted avg      0.929     0.770     0.831     21682
```

### Decile lift (riskiest first)

| decile | rows | declines | min_p | max_p | decline_rate_% | lift | cum_capture_% |
|---|---|---|---|---|---|---|---|
| 1 | 2169 | 414 | 0.1276 | 0.472 | 19.09 | 3.63 | 36.3 |
| 2 | 2168 | 204 | 0.0821 | 0.1275 | 9.41 | 1.79 | 54.2 |
| 3 | 2168 | 166 | 0.0577 | 0.0821 | 7.66 | 1.46 | 68.8 |
| 4 | 2168 | 135 | 0.0419 | 0.0577 | 6.23 | 1.18 | 80.6 |
| 5 | 2168 | 79 | 0.0306 | 0.0419 | 3.64 | 0.69 | 87.5 |
| 6 | 2168 | 52 | 0.0224 | 0.0306 | 2.4 | 0.46 | 92.1 |
| 7 | 2168 | 44 | 0.016 | 0.0224 | 2.03 | 0.39 | 96.0 |
| 8 | 2168 | 24 | 0.0111 | 0.016 | 1.11 | 0.21 | 98.1 |
| 9 | 2168 | 18 | 0.0072 | 0.0111 | 0.83 | 0.16 | 99.6 |
| 10 | 2169 | 4 | 0.0024 | 0.0072 | 0.18 | 0.04 | 100.0 |

### Historical three-band analysis

| band | approved | declined |
|---|---|---|
| approve | 16000 | 443 |
| review | 1980 | 171 |
| decline | 2562 | 526 |

Figure: `reports/figures/23_pseudo_test.png` (ROC, PR, KS, gains).

## 3. Example explanations (train-part sample)

Customer reasons use only factors the applicant can act on; internal reasons (for the officer and the log) may include location and age.

| p | LTV | Loan | Past loans | Customer reasons | Internal reasons |
|---|---|---|---|---|---|
| 0.100 | 88.0 | 106,500 | NO_PAST_LOANS | The loan covers a high share of the vehicle's price; a larger down payment would help.<br>Loans for this vehicle model have needed extra checks more often in the past.<br>The loan amount is large compared with loans we usually approve. | LTV / down payment (+0.83 log-odds)<br>Vehicle model (+0.18 log-odds)<br>Age (+0.15 log-odds) |
| 0.018 | 71.3 | 74,132 | PAST_LOANS_ACTIVE | Your overall application profile compared with similar past applications.<br>How applications with similar details have been assessed before.<br>The combination of loan details you provided. | Location (pincode area / tier) (+0.48 log-odds)<br>Age (+0.08 log-odds) |
| 0.062 | 83.5 | 103,600 | NO_PAST_LOANS | The loan amount is large compared with loans we usually approve.<br>The loan covers a high share of the vehicle's price; a larger down payment would help.<br>Loans for this vehicle model have needed extra checks more often in the past. | Loan amount (+0.16 log-odds)<br>Location (pincode area / tier) (+0.15 log-odds)<br>LTV / down payment (+0.14 log-odds) |
| 0.011 | 80.8 | 117,861 | PAST_LOANS_ACTIVE | The loan amount is large compared with loans we usually approve.<br>Your overall application profile compared with similar past applications.<br>How applications with similar details have been assessed before. | Loan amount (+0.14 log-odds)<br>Age (+0.05 log-odds) |
| 0.018 | 72.6 | 117,758 | PAST_LOANS_ACTIVE | The loan amount is large compared with loans we usually approve.<br>Your overall application profile compared with similar past applications.<br>How applications with similar details have been assessed before. | Location (pincode area / tier) (+0.81 log-odds)<br>Loan amount (+0.14 log-odds) |
| 0.015 | 74.5 | 55,507 | NO_PAST_LOANS | We could not see an existing loan that shows your repayment track record.<br>Your overall application profile compared with similar past applications.<br>How applications with similar details have been assessed before. | Past loans active (+0.11 log-odds) |
| 0.013 | 72.9 | 114,300 | NO_PAST_LOANS | The loan amount is large compared with loans we usually approve.<br>We could not see an existing loan that shows your repayment track record.<br>Your overall application profile compared with similar past applications. | Loan amount (+0.15 log-odds)<br>Age (+0.10 log-odds)<br>Past loans active (+0.06 log-odds) |
| 0.012 | 75.3 | 113,594 | NO_PAST_LOANS | The loan amount is large compared with loans we usually approve.<br>We could not see an existing loan that shows your repayment track record.<br>Loans for this vehicle model have needed extra checks more often in the past. | Loan amount (+0.10 log-odds)<br>Past loans active (+0.05 log-odds)<br>Vehicle model (+0.02 log-odds) |
| 0.023 | 76.3 | 119,210 | NO_PAST_LOANS | The loan amount is large compared with loans we usually approve.<br>Loans for this vehicle model have needed extra checks more often in the past.<br>We could not see an existing loan that shows your repayment track record. | Loan amount (+0.23 log-odds)<br>Age (+0.12 log-odds)<br>Vehicle model (+0.10 log-odds) |
| 0.127 | 94.8 | 87,112 | NO_PAST_LOANS | The loan covers a high share of the vehicle's price; a larger down payment would help.<br>We could not see an existing loan that shows your repayment track record.<br>The loan amount is large compared with loans we usually approve. | LTV / down payment (+1.48 log-odds)<br>Past loans active (+0.21 log-odds)<br>Loan amount (+0.05 log-odds) |

## Interpretation for grading

The binary confusion matrix uses the evaluated 80% model with cut-off 0.07. The table above records an earlier experimental banding. The website uses a binary threshold at 0.07 with a separate affordability verification flag. The full-data deployed model is not the source of untouched holdout scores. The three reproducible functional cases in scenario_summary.md were deliberately selected and do not estimate model accuracy or outcome prevalence. Historical labels are underwriting decisions, not observed defaults. Official holdout evaluation remains pending.
