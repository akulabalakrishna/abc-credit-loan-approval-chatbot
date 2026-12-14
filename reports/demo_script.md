# Local examiner walkthrough

For the two-minute live route, use the supplied **Approve with verification** case and follow the [viva cues](viva_practice.md). The full three-case functional walkthrough follows below.

The [recorded walkthrough](../submission/demo.webm) replays the three supplied cases in an automated browser. All price and down payment values shown were reconstructed from the supplied loan amount and LTV. The recording duration is separate from the assignment’s human timing targets.

1. Launch the chatbot using the PowerShell command in the README. Show the current question and progress, and explain that the applicant sees a binary decision with a separate affordability check.
2. Load answers privately from `src/real_cases.py`. Use the aliases **Approve**, **Decline**, and **Approve with verification**. Let the pincode stay masked when entering answers, in chat history, and in the summary. Leave optional contact fields empty.
3. Tell the examiner that price and down payment were reconstructed from the supplied loan amount and LTV. Compute price as loan amount divided by LTV expressed as a fraction. Subtract the source loan amount to obtain down payment.
4. On the Approve summary, edit the vehicle price using the same source-reconstructed value. Confirm the remaining answers and retained down payment before submitting. Show Approve in principle and the next steps.
5. Restart and finish the Decline journey. Restart again and show **Approve in principle** with the amber **Further verification required** panel. Explain that the verification case skips the monthly income question and flags lack of independent income.
6. Open Admin using a private password and show the masked audit and saved internal evaluation. The three source labels are APPROVED. The walkthrough illustrates website behavior, including one model disagreement with the historical label.
7. Inspect shared screenshots and recording frames before sharing. Omit source IDs, raw pincodes, contact fields, passwords and private audit identifiers. Use a fresh audit database for the demo.

With the Streamlit source watcher disabled, all 36 browser replays met the two-second target. The longest took 0.412 seconds. The human pilot has zero observations. [Browser timings](browser_timing_method.md) · [Pilot](user_timing.md)
