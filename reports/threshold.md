# Decision threshold (Day 6, 2026-11-03)

All numbers come from **out-of-fold** probabilities (none calibration) on the 80% train part (86,727 rows). The pseudo-test set was not used to choose anything here.

## Cost assumptions

| Item | Value | Basis |
|---|---|---|
| Typical loan | INR 90,037 | median Loan_Amount of the 80% train part |
| Default rate if a would-be-declined applicant is approved | 30% | assumed: share of underwriting-declined applicants who would default if approved |
| Loss given default | 40% | assumed: secured two-wheeler loan, loss after repossession and resale (~60% recovery) |
| Net margin on a good 24-month loan | 2.4% of the loan | assumed: net interest margin over the 24-month loan after funding, operating and collection costs, as a share of the loan |
| **C_FN** (false approval) | **INR 10,804** | loan × default rate × LGD |
| **C_FP** (good customer lost) | **INR 2,161** | loan × net margin |
| **Ratio C_FN : C_FP** | **5.0 : 1** | |

The target is a past underwriting **decline**, not an observed default; C_FN is therefore the expected loss from approving someone underwriting would have rejected. These are planning assumptions, not ABC Credit figures; the sensitivity table shows how the answer moves.

## Threshold comparison (per 10,000 applications, cost at 5:1)

| Rule | Threshold | Approval rate | DECLINED recall | Precision | F2 | False approvals | Lost good customers | Cost (INR lakh) |
|---|---|---|---|---|---|---|---|---|
| cost-optimal | 0.180 | 95.4% | 20.8% | 23.8% | 0.214 | 416 | 352 | 52.55 |
| max F2 | 0.080 | 79.5% | 57.4% | 14.7% | 0.363 | 224 | 1750 | 61.99 |
| recall >= 60% (chosen) | 0.070 | 75.7% | 62.5% | 13.5% | 0.363 | 197 | 2098 | 66.62 |
| 0.5 | 0.500 | 100.0% | 0.0% | 0.0% | 0.000 | 526 | 0 | 56.79 |

## Sensitivity to the cost ratio

| C_FN : C_FP | Cost-optimal threshold | Recall there | Approval rate there | Extra cost of the chosen threshold |
|---|---|---|---|---|
| 3 : 1 | 0.270 | 6.9% | 98.8% | +73.5% |
| 5 : 1 | 0.180 | 20.8% | 95.4% | +26.8% |
| 10 : 1 | 0.085 | 55.0% | 81.0% | +2.4% |

For calibrated probabilities a threshold t is cost-optimal when C_FN : C_FP = (1 − t) / t. The chosen t = 0.070 is therefore optimal for a ratio of about **13 : 1**.

## Justification

The project adopts a DECLINED recall target ≥ 60% (a project choice, not a numerical requirement in the assignment brief). With the assumed 5:1 costs the cheapest threshold (0.180) catches only 21% of the applications underwriting declined, so we choose the **cheapest threshold that meets the recall target: t = 0.070**. It catches 62.5% of declines while auto-approving 75.7% of applicants. The price is 27% more expected cost than the 5:1 optimum, which is the cost of the business rule; it is the right choice if a missed decline really costs about 13× a lost customer, or if regulatory/portfolio-quality limits make recall a hard constraint. The current website declines at or above 0.07. Ages outside 18–60 are declined before model scoring. Affordability verification is displayed separately.
