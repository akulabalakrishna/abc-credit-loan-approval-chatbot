# Viva evidence

## Two-minute walkthrough

Before the viva, open the applicant page at the greeting and have the **Approve with verification** case card ready off-screen. In a separate tab, sign in to Admin privately. After submitting the case, refresh the signed-in Admin view using its navigation so it reads the latest audit.

| Time | Show and say |
|---|---|
| 0:00–0:45 | From the greeting, enter the supplied verification case using the private case card. Say “The price and down payment come from the supplied loan amount and LTV.” Point out the masked pincode at the summary, then submit. |
| 0:45–1:00 | Point to **Approve in principle**, the separate amber **Further verification required** panel, and **Next steps**. Say “The model scored this at 0.044492. The affordability rule flags lack of independent income.” |
| 1:00–1:20 | Open Admin and show **Recent sessions (masked)**. Point to the decision, score, masked pincode and recorded scoring time. Expand **Saved internal model evaluation**. |
| 1:20–2:00 | Say “The 80% fit was evaluated on 21,682 held-out rows. At 0.07 it caught 697 of 1,140 historical declines, giving 61.1% Declined recall. It also incorrectly declined 4,542 historical approvals, so 697 of 5,239 predicted declines were correct, giving 13.3% Declined precision. The cutoff met our internal 60% recall target. The website runs the separate full-data fit. The examiner’s official score is pending.” |

The slots are rehearsal cues. The [masked recording](../submission/demo.webm) can cover the case flow during a live demo interruption.

Open the chatbot locally with Streamlit. Show the three verified real-data scenarios using case aliases and masked identifiers. The app returns Approve when the model probability is below 0.07 and Decline at 0.07 or above. Hard eligibility rules take precedence. Affordability concerns appear as a separate verification status.

| Case | Current result | Probability of decline |
|---|---|---|
| Approval case | Approve | 0.018585 |
| Decline case | Decline | 0.176542 |
| Verification case | Approve with further verification | 0.044492 |

All three source labels are APPROVED. These cases illustrate app behavior. The price is reconstructed as the source loan divided by the source LTV fraction. Re-enter that same price in the edit flow and show that the down payment is retained. The source provides no corrected dealer quotation.

Explain why approve-all accuracy is misleading when historical declines account for about 5.26% of records. The saved internal holdout has 21,682 applications. At 0.07 it achieved 77.0% accuracy, 61.1% Declined recall and 13.3% Declined precision. ROC AUC was 0.7836 and PR AUC was 0.1843. These figures come from the evaluated 80% model. The chatbot uses the full-data model. Historical labels record underwriting decisions. At 0.07 the model caught 697 of 1,140 historical declines and incorrectly declined 4,542 historically approved applications. Approve-all reached 94.7% accuracy and caught zero declines.

With the Streamlit source watcher disabled, all 36 browser replays met the two-second target. The longest took 0.412 seconds. The human pilot has zero observations. The examiner still needs to supply the official input and format or confirm private scoring. [Browser timing evidence](browser_timing_method.md)

Explain how SQLite records masked inputs, answers, features, scores and timings. Audit write failures pause the application for retry. See coverage_gaps.md for remaining verification limits.

## Practice questions

| Question | Answer to give |
|---|---|
| Which evaluation numbers can you defend? | On the 21,682-row internal holdout, the 80% fit achieved 77.0% accuracy, 61.1% Declined recall and 13.3% Declined precision. The full-data website fit serves the app. The official test set was reserved and its performance is unknown. |
| Why use 0.07? | The historical data has few declines. The 0.07 cutoff catches more labeled declines at the cost of more false declines. State both recall and precision so the examiner sees the trade-off. |
| Why can an approved case need further verification? | Approve is the binary model-and-policy outcome. Independent-income verification is a separate affordability step, shown by the amber panel. |
| Why does one demo decision disagree with the source label? | The demo cases were chosen to exercise the website. The Decline case had an APPROVED historical label and the model scored it above the cutoff. The examples provide functional coverage. |
| What supports the speed targets? | All 36 browser runs met two seconds with the watcher disabled, across six fresh launches. The 102-second human estimate awaits five participants. |
| How do you protect private information? | Show the shortened pincode and the password-protected local Admin screen. SQLite keeps masked audit evidence, and the archive excludes the private audit database and credentials. |

The live viva and examiner feedback are recorded when they occur.
