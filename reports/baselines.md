# Benchmarks on the pseudo-test set (Day 10)

All methods are scored on the same 21,682 pseudo-test rows (1,140 declined) that the evaluated (80%) model never saw. Rate-matched methods decline exactly the model's share (24.2% of applicants), so precision and recall compare like with like. Cost per application uses the Day 6 assumptions (missed decline INR 10,804, wrongly declined good applicant INR 2,161).

| Method | Cut-off | Accuracy | Precision (DECLINED) | Recall (DECLINED) | F1 | Approval rate | Expected cost / application |
|---|---|---|---|---|---|---|---|
| Approve everyone | - | 94.7% | 0.0% | 0.0% | 0.000 | 100.0% | INR 568 |
| Random declines (mean of 100 draws) | same decline rate | 73.1% | 5.3% | 24.2% | 0.086 | 75.8% | INR 926 |
| LTV-only rule (decline highest LTV) | same decline rate | 76.2% | 11.7% | 53.7% | 0.192 | 75.8% | INR 724 |
| Logistic regression, same 5 questions | same decline rate | 77.0% | 13.4% | 61.4% | 0.219 | 75.8% | INR 672 |
| Our model, max-accuracy threshold (t = 0.52, from OOF) | t = 0.52 | 94.7% | 0.0% | 0.0% | 0.000 | 100.0% | INR 568 |
| **Our model, chosen threshold (t = 0.07)** | t = 0.07 | 77.0% | 13.3% | 61.1% | 0.219 | 75.8% | INR 673 |

**Reading the table**

- **Accuracy is the wrong benchmark.** Approve-everyone scores 94.7% but catches 0 of 1,140 risky applicants. Maximising out-of-fold accuracy picks t = 0.52, which also approves everyone: on this data, chasing accuracy means switching the model off.
- **Against fair benchmarks the model wins.** It declines the same share as each rate-matched baseline. Its precision is 2.5x random (13.3% vs 5.3%) and 1.14x the LTV-only rule (11.7%). Recall is 61.1% vs 24.2% and 53.7%.
- **Logistic regression ties at this operating point** (precision 13.4%, recall 61.4%). The 5 questions carry most of the signal, so the model family matters less than the question choice. LightGBM was kept because it had the best CV PR-AUC (reports/model_comparison.md), it reads unseen categories natively, and it gives exact per-applicant SHAP reasons. The gain over a linear model is small, and the report says so.
- **Cost: approve-everyone is cheaper under the assumed 5:1 costs** (INR 568 vs INR 673 per application), as reports/threshold.md already shows. t = 0.07 beats approve-all only when a missed decline costs more than 6.5x a lost good customer (FP 4,542 / FN avoided 697). The threshold is set by the 60% recall target, not by the 5:1 assumption.
