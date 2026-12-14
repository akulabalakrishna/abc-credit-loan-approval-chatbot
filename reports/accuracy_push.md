# Accuracy push: can we beat approve-all accuracy? (2026-11-22)

`src/accuracy_push.py` (tune -> score -> report). Models, thresholds and band cut-offs were all chosen on 5-fold stratified
OOF predictions of the 80% train part (random_state = 42); the thresholds file (sha256 `b40e1285be3b`) was
written before the 21,682-row pseudo-test was scored (1 completed scoring; 1 earlier attempt crashed before any score was saved or metric computed, see `reports/accuracy_push_scoring_attempts.txt`). Gender is not a feature. Frozen files were hash-checked
at the start and end of every stage.

**Answer.** Approve-all: 94.742% (20,542 correct). Pre-registered challenger d (d. Average of best two, lowest OOF
log-loss) at its OOF threshold t_acc = 0.5050: **94.756% (20,545 correct), so 94.74% is
BEATEN by 3 row(s)**, but the gain is NOT statistically significant: McNemar exact p = 0.375
(4 declines caught vs 1 good applicant(s) declined), paired-bootstrap
difference +0.014 points [95% CI -0.005, +0.032].
It declines 5 of 21,682 applicants (recall 0.4%). For context only (not
pre-registered; picking the best of these after seeing the test would be test-set selection): frozen 94.742% (+0 rows, McNemar p = 1); a 94.742% (+0 rows, McNemar p = 1); b 94.765% (+5 rows, McNemar p = 0.0625); c 94.756% (+3 rows, McNemar p = 0.25).

**Why so small (step 1).** Accuracy-optimal rules decline only when P(decline) > 0.5. Frozen model: max pseudo-test
probability 0.472, 0 rows >= 0.5 (OOF max 0.515, 1
row); its OOF t_acc = 0.4925 declines 0 pseudo-test rows, i.e. it *is* approve-all.
Challengers (max p / rows >= 0.5): a 0.486 / 0, b 0.542 / 4, c 0.663 / 9, d 0.603 / 5.

## Candidates (OOF, 80% train part)
| Candidate | OOF log-loss | OOF ROC-AUC | OOF PR-AUC | t_acc | OOF acc at t_acc (approve-all) | Optuna trials |
|---|---|---|---|---|---|---|
| Frozen LightGBM (5 questions) | 0.17870 | 0.7831 | 0.1714 | 0.4925 | 94.744% (94.744%) | - |
| a. LightGBM, 14 raw fields | 0.17913 | 0.7803 | 0.1696 | 0.5000 | 94.747% (94.744%) | 60 |
| b. LightGBM + target encoding | 0.17793 | 0.7848 | 0.1804 | 0.4650 | 94.749% (94.744%) | 60 |
| c. CatBoost, rich fields | 0.17811 | 0.7839 | 0.1816 | 0.5725 | 94.749% (94.744%) | 9 |
| d. Average of best two | 0.17758 | 0.7862 | 0.1833 | 0.5050 | 94.751% (94.744%) | - |

## Pseudo-test comparison (cost in INR per application: C_FP 2,161; C_FN 10,804 at 5:1, 28,093 at 13:1)
| Rule (pseudo-test) | Accuracy [95% CI] | Bal. acc | ROC-AUC | PR-AUC | Prec | Recall | F1 | MCC | Approval | # DECLINED | Cost/app 5:1 | Cost/app 13:1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve everyone | 94.742% [94.45%, 95.03%] | 50.0% | n/a | n/a | 0.0% | 0.0% | 0.000 | 0.000 | 100.0% | 0 | 568 | 1,477 |
| Frozen @ 0.07 (risk mode) | 77.009% [76.43%, 77.56%] | 69.5% | 0.7836 | 0.1843 | 13.3% | 61.1% | 0.219 | 0.203 | 75.8% | 5,239 | 673 | 1,027 |
| Frozen @ t_acc 0.4925 | 94.742% [94.45%, 95.03%] | 50.0% | 0.7836 | 0.1843 | 0.0% | 0.0% | 0.000 | 0.000 | 100.0% | 0 | 568 | 1,477 |
| a. LightGBM, 14 raw fields @ t_acc 0.5000 | 94.742% [94.45%, 95.03%] | 50.0% | 0.7814 | 0.1742 | 0.0% | 0.0% | 0.000 | 0.000 | 100.0% | 0 | 568 | 1,477 |
| b. LightGBM + target encoding @ t_acc 0.4650 | 94.765% [94.47%, 95.05%] | 50.2% | 0.7894 | 0.1931 | 100.0% | 0.4% | 0.009 | 0.064 | 100.0% | 5 | 566 | 1,471 |
| c. CatBoost, rich fields @ t_acc 0.5725 | 94.756% [94.47%, 95.05%] | 50.1% | 0.7889 | 0.1898 | 100.0% | 0.3% | 0.005 | 0.050 | 100.0% | 3 | 567 | 1,473 |
| d. Average of best two @ t_acc 0.5050 | 94.756% [94.46%, 95.05%] | 50.2% | 0.7909 | 0.1931 | 80.0% | 0.4% | 0.007 | 0.051 | 100.0% | 5 | 566 | 1,472 |
| d. Average of best two @ t_risk 0.0750 (risk mode) | 78.715% [78.18%, 79.25%] | 69.5% | 0.7909 | 0.1931 | 14.0% | 59.1% | 0.226 | 0.209 | 77.8% | 4,823 | 646 | 1,017 |

## Three-band auto-decision (cut-offs from OOF; approve cut-off = risk-mode threshold, so >= 60% of declines are never auto-approved)
| Model | Cut-offs (OOF) | Coverage | Auto-decided accuracy | Reaches approve-all? | Review per 10,000 | Decline-band precision | Declines not auto-approved |
|---|---|---|---|---|---|---|---|
| Frozen | approve < 0.0700, decline >= 0.2125 | 78.8% (OOF 78.6%) | 94.676% (OOF 94.812%) | no | 2,117 | 28.0% | 61.1% |
| Challenger d | approve < 0.0750, decline >= 0.2075 | 80.7% (OOF 80.5%) | 94.737% (OOF 94.825%) | no | 1,929 | 29.0% | 59.1% |

Both band rules reach the approve-all accuracy on OOF; on the pseudo-test: frozen 94.676% (not reached, short by 0.066 points, about 11 row(s)); challenger d 94.737% (not reached, short by 0.005 points, about 1 row(s)). Without the
approve-cut-off anchor the optimum is the trivial "approve everyone" (100% coverage at exactly approve-all accuracy).

Figure: `reports/figures/26_accuracy_push.png` (OOF accuracy and DECLINED recall vs threshold).

## Two operating points
* **Accuracy mode** (benchmark answer only): challenger d at t_acc = 0.5050: accuracy 94.756%,
  recall 0.4%, MCC 0.051. Produce it with `python src/predict.py --input <csv> --output <csv>
  --model challenger --mode accuracy` (pseudo-test file: `reports/predictions_pseudo_test_accuracy_mode.csv`). The frozen model has
  no real accuracy mode: its t_acc declines nobody.
* **Risk mode** (deployed): frozen model at t = 0.07: accuracy 77.01%, balanced accuracy
  69.5%, recall 61.1%, MCC 0.203. Challenger d in risk mode
  (OOF t = 0.0750): recall 59.1%, precision 14.0%, accuracy 78.72%.

## Recommendation
**Submit risk mode: the frozen model at t = 0.07** (website unchanged). It is the only rule here that meets the recall >= 60% policy on the pseudo-test (61.1%), and it beats approve-all on every metric that does not reward the majority class: balanced accuracy 69.5% vs 50.0%, MCC 0.203 vs 0, PR-AUC 0.184 vs prevalence 0.053. Quote accuracy mode only as the answer to the accuracy benchmark: 94.74% is beaten by 3 row(s), within noise, at the price of recall 61.1% -> 0.4%.

Cost (threshold.md): at 5:1 risk mode costs INR 673/app vs approve-all 568 and accuracy mode 566 (cheapest row: b. LightGBM + target encoding @ t_acc 0.4650); as threshold.md already states, t = 0.07 only pays above about 6.5:1. At 13:1 risk mode costs 1,027 vs approve-all 1,477 and accuracy mode 1,472 (cheapest row: d. Average of best two @ t_risk 0.0750 (risk mode), 1,017).

Challenger d beat the frozen model on both pseudo-test ROC-AUC (0.7909 vs 0.7836) and PR-AUC (0.1931 vs 0.1843), so it is saved in `models/challenger/` and selectable with `python src/predict.py --model challenger`. It is not switched in: its risk-mode threshold (chosen on OOF) gives recall 59.1% on the pseudo-test, below the 60% target, and the website keeps t = 0.07 unless you approve a change.
