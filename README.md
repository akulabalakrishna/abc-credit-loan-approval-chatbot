# ABC Credit — Two-Wheeler Loan Approval Chatbot

A real-time two-wheeler loan underwriting assistant built with **LightGBM**, **TreeSHAP**, **Streamlit**, and **SQLite**. The application collects a minimal set of applicant inputs through a deterministic state machine, enforces eligibility and affordability policy rules, scores credit risk with an Optuna-tuned LightGBM pipeline, and logs masked audit trails with zero raw PII stored.

## Key Results

| Metric | Value | Notes |
|---|---|---|
| Minimal feature set | 5 model questions | Age, Vehicle Model, Down Payment, Pincode, Active Loans (`99.67%` of 9-question CV ROC-AUC) |
| Internal holdout ROC-AUC | `0.7836` | `21,682` untouched stratified holdout rows (`models/model_80pct.joblib` recipe) |
| Internal holdout PR-AUC | `0.1843` | `3.5x` lift over `5.26%` base decline rate |
| Declined recall (`t = 0.07`) | `61.1%` | `697 / 1,140` historical declines caught (`13.3%` precision, `69.5%` balanced accuracy) |
| Model scoring latency (p95) | `5.64 ms` | `175.60 ms` full pipeline + TreeSHAP (`benchmark.py`, warm single-row) |
| Browser end-to-end SLA (`<= 2 s`) | `36 / 36` passed | `0.296 s` first-submit median in workspace browser runs (`server.fileWatcherType = "none"`) |

## Architecture & Privacy

1. **Deterministic Interaction Layer (`app/app.py`, `app/dialogue.py`, `app/validators.py`)**: One-question-at-a-time Streamlit chat UI with rule-based amount/text parsing (`25k`, `2.5 lakh`, English number words), edit-before-submit summary, and vehicle price confirmation.
2. **Decision Boundary (`app/policy.py`, `app/scorer.py`)**:
   - Hard eligibility rules check age (`18–60`), loan range (`INR 15,000–3,00,000`), and `0 < LTV <= 100` prior to model inference.
   - Clean applicants are scored by `models/model.joblib` (`DataCleaner -> FeatureBuilder -> LGBMClassifier`, cutoff `t = 0.07`).
   - Separate affordability verification flags (`NO_OWN_INCOME`, `FOIR_ABOVE_50`) appear in an independent amber panel.
   - `src/explain.py` computes local **TreeSHAP** attributions mapped to plain-English customer reasons.
3. **PII Protection & Audit Logging (`app/pii.py`, `app/logger.py`, `app/pages/1_Admin.py`)**:
   - Regex redaction for PAN, Aadhaar, phone, and email in free text; pincodes masked to 4 digits (`5021**`).
   - Optional follow-up contact identifiers stored strictly as salted SHA-256 hashes.
   - Every session, input event, engineered feature vector, score, and policy hit is logged to `logs/chatbot.db` (SQLite WAL mode) and viewable on the password-protected **Admin** page.

## Repository Structure

```text
├── app/                      # Streamlit web app, dialogue state machine, validators, policy, scorer, PII, logger
│   └── pages/1_Admin.py      # Password-protected audit dashboard
├── src/                      # Data audit, cleaning, feature selection, training, evaluation, prediction CLI, reports
├── models/                   # Serving pipeline (model.joblib), metadata, and vehicle/pincode lookup tables
├── data/                     # Split metadata (split_ids.json) and holdout prediction examples
├── notebooks/                # Executed EDA notebook and reproducible builder script
├── tests/                    # Automated unit, integration, privacy, and UI tests
├── reports/                  # Evaluation summaries, figures, final report (PDF/DOCX), and benchmark artifacts
├── docs/                     # Project brief
├── requirements.txt          # Top-level pinned Python 3.11 dependencies
└── requirements-lock.txt     # Full transitive dependency lockfile
```

> **Note:** Raw training data (`data/training_data.csv`), local SQLite logs (`logs/`), `.venv/`, and experimental challenger binaries (`models/challenger/`) are excluded from the repository via `.gitignore`. The primary serving model (`models/model.joblib`) and lookup tables are included so the web app can run directly after cloning.

## Quickstart

### 1. Environment Setup (Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

### 2. Launch the Chatbot Locally

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address 127.0.0.1 --server.port 8501
```

Open `http://127.0.0.1:8501`. To enable the **Admin** dashboard, set `ADMIN_PASSWORD` in `.streamlit/secrets.toml` (git-ignored) or via environment variable before launching.

### 3. Batch Scoring & Verification

```powershell
# Run the test suite
.\.venv\Scripts\python.exe -B -m pytest -q

# Score an unseen CSV with the frozen pipeline
.\.venv\Scripts\python.exe -B src/predict.py --input path/to/applicants.csv --output predictions.csv
```

## Documentation & Evidence

- Final Report: [reports/report_final.pdf](reports/report_final.pdf) ([DOCX](reports/report_final.docx))
- Architecture & Audit Schema: [reports/architecture.md](reports/architecture.md), [reports/logging_schema.md](reports/logging_schema.md)
- Model Evaluation & Benchmarks: [reports/evaluation.md](reports/evaluation.md), [reports/accuracy_benchmark.md](reports/accuracy_benchmark.md), [reports/precision_tradeoff.md](reports/precision_tradeoff.md)
- Latency & Verification: [reports/latency.md](reports/latency.md), [reports/browser_timing_method.md](reports/browser_timing_method.md), [reports/reproducibility.md](reports/reproducibility.md)
