# ABC Credit Loan Approval Chatbot — Viva Defense Master Guide
**Candidate:** Akula Balakrishna | **Roll Number:** ZDA25M012  
**Course:** Z6008 Elective: Generative AI & Agentic AI  
**Faculty Guide:** Prof. Naveen N (9 Naveen N 201) | **Institution:** IIT Madras Zanzibar Campus  
**Presentation Deck:** `reports/ABC_Credit_Loan_Approval_Chatbot_ZDA25M012.pptx` (11 slides)

---

## 🎯 Executive Presentation Strategy
- **Target Time:** 7–9 minutes total presentation + 5 minutes Q&A.
- **Presenter Mode:** Keep PowerPoint in **Presenter View** (`Alt + F5`). Use the **Speaker Notes** for the spoken script and this guide for likely questions.
- **Tone:** Calm, precise, academic, and empirically grounded. Never guess numbers — use the exact figures listed below.

---

## 📑 Slide-by-Slide Defense Breakdown

### Slide 01 — Title and candidate introduction
**Slide title** ABC Credit Loan Approval Chatbot
- **Candidate:** Akula Balakrishna (Roll: `ZDA25M012`) | Guide: Prof. Naveen N (9 Naveen N 201)
- **What to Say (30s):**
  > "Good morning, respected examiners. I am Akula Balakrishna, roll number ZDA25M012, from course Z6008 Elective: Generative AI and Agentic AI, guided by Prof. Naveen N at IIT Madras Zanzibar Campus. Today, I present the ABC Credit Loan Approval Chatbot: an instant, real-time, auditable two-wheeler credit risk underwriting system powered by machine learning and deterministic policy rules."
- **Hard Numbers:**
  - Candidate Roll: `ZDA25M012`
  - Course: Z6008 Elective: Generative AI & Agentic AI
  - Guide: Prof. Naveen N (9 Naveen N 201)
- **Winning Answers:**
  - *Q: What is the primary business goal?*  
    **A:** To eliminate dealership friction by giving two-wheeler loan applicants an in-principle decision in under 2 minutes and under 2 seconds, while identifying over 60% of historical declines and maintaining zero PII leakage.

---

### Slide 02 — Agenda
**Slide title** What We Will Cover
Preview the business goals, dataset, exploratory analysis, model, evaluation, system architecture and privacy, the live demo, and the next steps.

---

### Slide 03 — Introduction and objectives
**Slide title** Business Problem & Project Goals
**On the slide** Four project objectives and a comparison of application speed and risk assessment.
- **What to Say (40s):**
  > "ABC Credit finances two-wheelers across India. At dealerships, customers demand immediate answers, but the lender must prudently identify past decline patterns. We established four core objectives: First, Application Speed X ≤ 120 seconds using minimal inputs. Second, Real-Time SLA Y ≤ 2.0 seconds from submission to decision. Third, ML Risk Assessment achieving at least 60% historical decline recall and ≥ 0.76 ROC-AUC under severe 18:1 class imbalance. Fourth, Complete Governance with 100% decision logging and zero raw PII leaks. Most importantly, we enforce a strict Golden Rule: credit decisions are strictly made by the ML model and deterministic policy rules."
- **Hard Numbers:**
  - Application Speed (X): ≤ 120s (simulated: ~102s)
  - Real-Time SLA (Y): ≤ 2.0s (achieved: 0.296s median)
  - Decline Recall: ≥ 60.0% (achieved: 61.1%)
  - Base Decline Rate: 5.26% (18 approvals for every 1 decline)
- **Winning Answers:**
  - *Q: Why target 60% decline recall rather than 90% or 100%?*  
    **A:** Because declines represent only 5.26% of applicants. Pushing recall to 90% would cause a massive spike in false declines, rejecting creditworthy borrowers and destroying NBFC loan volume. 60% recall balances risk control against lender revenue.

---

### Slide 04 — Dataset and data cleaning
**Slide title** 108,423 Applications: Imbalance & Fixes
**On the slide** Dataset totals, class imbalance, and the data-cleaning decisions.
- **What to Say (40s):**
  > "Data hygiene was rigorously executed across 108,423 historical records with 17 fields. We dropped 1 blank row and 13 duplicate entries, leaving 108,409 clean instances. The historical decline rate is 5.26% (5,698 declines vs 102,711 approvals) — an 18-to-1 class imbalance. We addressed all data quality issues: 19 blank ages were median-filled; 626 zero-salary rows (mostly students) and 65 zero-LTV rows were treated as missing; extreme salary outliers were capped; vehicle model spellings were normalized; and rare categories were grouped into OTHER. As shown in the right-hand plots, decline rates rise monotonically across LTV deciles, from 0.6% in decile 1 up to 14.7% in decile 10, confirming LTV as the dominant credit risk signal."
- **Hard Numbers:**
  - Raw Records: 108,423 | Clean Instances: 108,409 (1 blank + 13 duplicates removed)
  - Historical Declines: 5,698 (5.26%) | Approvals: 102,711 (94.74%)
  - LTV Gradient: Decile 1 = 0.6% decline rate -> Decile 10 = 14.7% decline rate
- **Winning Answers:**
  - *Q: Why keep applicants aged 61-69 in training if policy limits lending to 18-60?*  
    **A:** Retaining them in training ensures the model learns the full empirical risk distribution without truncating boundary information. In the live chatbot, a deterministic policy rule stops applicants outside 18-60 before model scoring.
  - *Q: Why treat zero salary as missing rather than an outright rejection?*  
    **A:** 601 of the 626 zero-salary applicants were legitimate students or dependent family members applying with a parent/co-borrower. In our architecture, salary is evaluated by the independent affordability policy rule, not by the statistical risk model.

---

### Slide 05 — EDA and feature selection
**Slide title** Key Patterns & Five Model Questions
**On the slide** Loan-to-value patterns, the five questions, and their estimated time cost.
- **What to Say (40s):**
  > "To satisfy our customer speed target (X ≤ 2 min), we performed forward feature selection to identify the minimal predictive feature set. We discovered that just 5 predictive inputs retain 99.67% of the 9-question baseline ROC-AUC (0.7681 vs 0.7706). Rather than asking for loan amount directly, we ask for Vehicle Model and Down Payment, which automatically computes Loan Amount and LTV — the single most powerful predictor. Our 5 model questions are: 1. Applicant Age; 2. Vehicle Model (retrieving catalog price); 3. Down Payment (deriving LTV); 4. Pincode (target-encoded to geographic risk); and 5. Active Existing Loans. Employment and Income are decoupled and validated separately by deterministic policy rules."
- **Hard Numbers:**
  - 5 Model Questions: Age, Vehicle Model, Down Payment, Pincode, Active Loans
  - AUC Retention: 0.7681 (5 questions) vs 0.7706 (9 questions) = 99.67% retained!
  - Time Saved: Dropping 4 questions eliminates nearly half the form friction with only 0.0025 AUC loss.
  - Math: $\text{Loan Amount} = \text{Price} - \text{Down Payment}$; $\text{LTV} = \frac{\text{Loan Amount}}{\text{Price}}$.
- **Winning Answers:**
  - *Q: How did you select the 5 questions?*  
    **A:** Step-wise forward feature selection evaluating 5-fold cross-validated AUC. Adding questions beyond these 5 (like qualification or residence) gave less than 0.33% AUC gain while doubling customer friction.
  - *Q: Why ask for Down Payment instead of Loan Amount directly?*  
    **A:** Borrowers know the bike model they want and the cash in their pocket, but rarely know the exact loan amount after dealer fees. Deriving loan amount and LTV from model price and down payment guarantees verified LTV.

---

### Slide 06 — Methodology and model
**Slide title** Our Pipeline & Choosing LightGBM
**On the slide** Training and deployment flow, plus the model selection and tuning results.
- **What to Say (40s):**
  > "We implemented a strict Dual-Track methodology to guarantee scientific rigor and zero data leakage: Track A is our Scientific Evaluation Track. We split the cleaned 108,409 rows into an 80% training set (86,727 rows) and a strictly untouched 20% holdout set (21,682 rows). We ran 5-fold stratified cross-validation on the training set, tuning hyperparameters across 60 Optuna Bayesian trials, which shrank the train-validation gap from 0.190 to 0.086. We then selected the 0.070 decision threshold on out-of-fold predictions. Track B is our Production Deployment Track: we froze the optimal hyperparameters and refit the model on 100% of the cleaned data (108,409 rows) to power the live Streamlit chatbot."
- **Hard Numbers:**
  - Track A (Evaluation): 80% Train (86,727 rows, 5-fold CV) + 20% Holdout (21,682 rows)
  - Optuna Tuning: 60 trials; over-fitting gap cut from 0.190 to 0.086
  - CV Performance: PR-AUC 0.173, ROC-AUC 0.783
  - Track B (Production): 100% Refit on 108,409 rows with frozen hyperparameters
- **Winning Answers:**
  - *Q: Why refit on 100% data for deployment instead of using the 80% model?*  
    **A:** In industry practice, once hyperparameters and threshold (0.070) are validated on holdout data without leakage, refitting on all 108,409 rows maximizes pincode coverage and statistical sample size for production inference.
  - *Q: Why choose LightGBM over XGBoost or CatBoost?*  
    **A:** LightGBM achieved the highest cross-validated PR-AUC (0.173) and ROC-AUC (0.783), natively handles categorical histogram bins, trains in under 1 second, and delivers ultra-fast 5.6 ms p95 inference.

---

### Slide 07 — Threshold, results and benchmark
**Slide title** Cut-off t = 0.07 & Internal Test (21,682 Rows)
**On the slide** The 0.07 cutoff, the holdout confusion matrix, and the approve-all benchmark.
- **What to Say (45s):**
  > "Here is our empirical holdout evidence evaluated on 21,682 untouched records at cutoff t = 0.070. The model caught 697 out of 1,140 historical declines, achieving 61.1% recall and surpassing our project requirement of ≥ 60.0%. Overall accuracy is 77.0%, ROC-AUC is 0.7836, and PR-AUC is 0.1843 — which is 3.5 times the 0.053 random baseline. Most importantly, look at the Naive Benchmark trap: a naive 'Approve Everyone' strategy achieves 94.7% accuracy, but it catches exactly ZERO declines (0% recall), which would cause catastrophic credit losses! Our model achieves a balanced accuracy of 69.5% versus 50.0% for naive guessing. Furthermore, the 13.3% precision represents a 2.5x lift over the 5.3% base rate."
- **Hard Numbers:**
  - Holdout N = 21,682 | Cutoff: $t = 0.070$
  - Confusion Matrix: $16,000 \text{ TN}$ | $4,542 \text{ FP}$ | $443 \text{ FN}$ | $697 \text{ TP}$
  - Recall (Declined): 61.1% (697 / 1,140) $\implies$ Exceeds $\ge 60.0\%$ target!
  - Precision (Declined): 13.3% $\implies$ 2.5x lift over 5.26% base rate!
  - Accuracy: 77.0% (16,697 / 21,682) | Balanced Accuracy: 69.5% vs 50.0% naive
  - Discrimination: ROC-AUC 0.7836 | PR-AUC 0.1843 (3.5x the 0.053 random baseline)
  - Cost Ratio: Assumed default loss ₹10,804 vs false decline loss ₹2,161 (5:1 ratio).
- **Winning Answers:**
  - *Q: Why is precision only 13.3%? Is that acceptable?*  
    **A:** Yes, in credit risk with severe 18:1 class imbalance (5.26% base rate), 13.3% precision is a 2.5x lift over baseline. Prioritizing higher precision collapses recall and misses high-risk defaults. The cost of a default (₹10,804) is 5x higher than the cost of a false decline (₹2,161).
  - *Q: How do you defend 77.0% accuracy against someone claiming 94.7% accuracy?*  
    **A:** 94.7% accuracy is trivial and useless because it approves every single applicant and catches 0% of declines. In imbalanced risk domains, accuracy is a deceptive metric; balanced accuracy (69.5% vs 50.0%), PR-AUC (0.184 vs 0.053), and recall (61.1% vs 0%) prove our model's true economic value.

---

### Slide 08 — Architecture and privacy
**Slide title** Decoupled Engine, PII Masking & Audit Log
**On the slide** Decision flow and a list of the fields recorded in SQLite.
- **What to Say (45s):**
  > "This is our master decision architecture. When an applicant submits answers, execution flows through three decoupled stages: Stage 1 is Input Validation and Regex PII Scrubbing. Stage 2 is Hard Eligibility Rules: if age is under 18 or over 60, or down payment exceeds vehicle price, the application is stopped immediately without calling the ML model. Stage 3 is the ML Decision Engine: clean features are fed to the frozen LightGBM classifier. If predicted decline probability is under 0.070, the loan is Approved in Principle; otherwise it is Declined with TreeSHAP local attribution explanations. Concurrently, an independent Affordability Check evaluates student/income status; if flagged, an Amber Verification Panel is attached. Every event is written asynchronously to SQLite with salted SHA-256 hashes."
- **Hard Numbers:**
  - Decision Cutoff: $t = 0.070$ ($p < 0.070 \implies \text{Approve}$; $p \ge 0.070 \implies \text{Decline}$)
  - Scoring Latency: 5.6 ms p95 LightGBM inference; 176 ms p95 full pipeline
  - Audit Write: 18 ms SQLite asynchronous transaction with salted SHA-256 hashes
- **Winning Answers:**
  - *Q: What happens if an applicant is rejected by a policy rule? Is the ML model invoked?*  
    **A:** No. Hard policy rules act as a front-line guardrail. If an applicant fails age limits (18-60) or minimum down payment, they receive an immediate policy decline, bypassing the ML model to save compute and avoid irrelevant explanations.
  - *Q: What is TreeSHAP used for in this architecture?*  
    **A:** TreeSHAP provides fast, exact local feature attribution to generate customer-friendly adverse action explanations (like high LTV or location risk) satisfying regulatory standards in under 15 ms.

---

### Slide 09 — Live demo
**Slide title** Chatbot in Action
**On the slide** Embedded video with three case cards. The standalone recording is at `submission/demo.webm`.
- **What to Say (45s):**
  > "Here is the interactive system in action alongside our information security architecture. The embedded recording shows three verified applicant test cases: Case 1 is an Instant Approval with p = 0.019 (well below 0.070). Case 2 is a Polite Decline with p = 0.177, showing grouped TreeSHAP reasons and a manual review referral. Case 3 is an In-Principle Approval with p = 0.044, where our independent affordability rule displays an Amber Panel flagging lack of independent income. On privacy: raw PII is scrubbed in real-time, pincodes display as 5021**, and applicant contacts are stored as irreversible salted SHA-256 hashes."
- **Hard Numbers:**
  - Video Runtime: 53.6s (`submission/demo.webm`, SHA-256 verified)
  - 3 Verified Scenarios:
    1. Case 1 (Approve): $p = 0.018585 < 0.070 \implies \text{Approve in principle}$
    2. Case 2 (Decline): $p = 0.176542 \ge 0.070 \implies \text{Decline with reasons}$
    3. Case 3 (Approve with Verification): $p = 0.044492 < 0.070 \implies \text{Approve} + \text{Amber Affordability Flag}$
  - PII Masking: Pincodes display as `5021**`; PAN/Aadhaar/Phone scrubbed via regex
  - Salted Cryptographic Audit: Contacts stored as salted SHA-256 hashes in SQLite.
- **Winning Answers:**
  - *Q: Why does Case 3 show 'Approved' but also an amber verification panel?*  
    **A:** Because creditworthiness and affordability are separated. The ML model approved the risk ($p = 0.044 < 0.07$), but the deterministic policy rule flagged that the applicant is a student with no independent income, triggering a request for a co-borrower proof.
  - *Q: How do you prove that sensitive PII is not leaked in the database or logs?*  
    **A:** In `app/pii.py`, regex filters strip PAN, Aadhaar, and phone patterns from all session logs; pincodes are truncated to 4 digits; and contact identifiers are hashed using a cryptographically salted SHA-256 function before reaching SQLite.

---

### Slide 10 — Conclusion and next steps
**Slide title** Targets Met & Future Scope
**On the slide** A scorecard of targets and evidence alongside the proposed next steps.
- **What to Say (40s):**
  > “The five questions retain 99.67% of the all-fields AUC. At the 0.07 cutoff, the model caught 61.1% of historical declines on the holdout. All 36 automated browser runs met the two-second decision target. Logging and redaction are in place. The human timing pilot and official test scoring are pending. Next steps include evaluating a three-band decision policy and monitoring drift.”
- **Hard Numbers:**
  - Decision speed and holdout recall met their targets. Human completion time is estimated at 102 seconds and awaits a five-person pilot.
  - Live Chatbot: Streamlit app at `http://127.0.0.1:8501`
  - Submission Archive: `submission/ABC_Credit_Submission.zip` (verified manifest)
- **Winning Answers:**
  - *Q: What is the proposed 3-band decisioning structure?*  
    **A:** Instead of a binary cutoff, cases with $p < 0.07$ are Auto-Approved, cases with $0.07 \le p < 0.1031$ are sent to human underwriters for Manual Review (yielding 17.0% precision), and cases with $p \ge 0.1031$ are Auto-Declined.
  - *Q: If you could deploy this tomorrow, what is the single biggest operational risk to monitor?*  
    **A:** Distributional drift in dealership LTV and geographic pincode mix. We would set up automated population stability index (PSI) monitoring on incoming applications against the baseline training distribution.

---

### Slide 11 — Thank you and questions
Invite questions and use the evidence below for follow-ups.

---

## Additional viva evidence — Automated decision timing
- **If asked about timing**
  > "To verify our real-time SLA (Y ≤ 2.0 seconds), we performed rigorous latency profiling. In initial end-to-end tests, we discovered a latency spike during the first submission caused by Streamlit's background module file watcher re-scanning disk files. By disabling `server.fileWatcherType = 'none'`, median first-submit latency plummeted from 1.912s down to 0.296s — an 84.5% speedup! LightGBM inference takes just 5.6 milliseconds (p95), and full pipeline processing with policy rules and TreeSHAP takes 176 milliseconds. In release verification, 36 out of 36 automated headless browser replays passed the 2.0-second SLA, with the slowest replay clocking in at 0.412 seconds."
- **Hard Numbers:**
  - Target SLA: $Y \le 2.0\text{ seconds}$
  - First-Submit Median: 0.296s (after 84.5% speedup from 1.912s)
  - Replay Compliance: 36 / 36 automated browser replays $< 2.0\text{s}$ (slowest: 0.412s)
  - Model Latency: 5.6 ms (p95) LightGBM scoring
  - Pipeline Latency: 176 ms (p95) full decision with rules and TreeSHAP
- **Winning Answers:**
  - *Q: What was the root cause of the initial latency spike, and how did you resolve it?*  
    **A:** Streamlit's default file watcher was hashing imported packages on the first interactive form submit. Adding `server.fileWatcherType = "none"` in `.streamlit/config.toml` eliminated the 1.6-second filesystem polling overhead, dropping median latency to 0.296 seconds.
  - *Q: Does generating TreeSHAP explanations slow down the chatbot?*  
    **A:** No. Because we use TreeSHAP for tree-based models and only 5 input features, computing local Shapley values takes under 15 milliseconds, easily fitting inside our 176 ms total budget.

---

## 🏆 The "Tough Question" Viva Cheat Sheet

| Question | The 15-Second Direct Answer |
|---|---|
| **"Why is your accuracy 77% when Approve-All is 94.7%?"** | *“Approve-all has 94.7% accuracy only because declines are 5.3% of the dataset, but it catches zero declines (0% recall), causing total default loss. Our model catches 61.1% of historical declines (697 out of 1,140) with balanced accuracy of 69.5% vs 50.0%.”* |
| **"Why is decline precision only 13.3%?"** | *“13.3% precision represents a 2.5x lift over the 5.26% base rate under severe 18:1 imbalance. The cost of a missed default (₹10,804) is 5x higher than a false decline (₹2,161), so cost-optimization prioritizes recall over precision.”* |
| **"Why did you use cutoff 0.07 instead of 0.5?"** | *“On 5.3% imbalanced data, a 0.5 threshold catches virtually zero declines. Cutoff 0.07 was chosen from asymmetric cost minimization on cross-validation folds, satisfying our requirement of ≥ 60% decline recall.”* |
| **"Why does Case 3 have an amber panel if it is approved?"** | *“Credit risk and affordability are strictly decoupled. The ML model approved the statistical risk ($p = 0.044 < 0.07$), but our policy rule flagged that the applicant is a student with no independent income, triggering an amber panel requesting co-borrower proof.”* |
| **"Why does Case 2 decline when the source historical label was Approved?"** | *“Historical labels record human underwriter decisions, not future defaults. The demo cases were selected to exercise all functional branches of the website. Case 2 had high LTV and scored $p = 0.177$, correctly triggering a decline.”* |
| **"How fast is your decision engine?"** | *“Pure LightGBM scoring takes 5.6 ms. The entire pipeline including policy checks and TreeSHAP takes 176 ms. In release smoke testing, all 36 browser replays finished under 2.0s with a median first submit of 0.296s.”* |
| **"How is customer data protected?"** | *“In `app/pii.py`, regex filters redact PAN, Aadhaar, and phone numbers in real time. Pincodes are masked to 4 digits (`5021**`), and contact details are stored strictly as irreversible salted SHA-256 hashes in SQLite.”* |
