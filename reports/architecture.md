# Architecture (Day 8)

Policy rules and the trained model make decisions inside the decision boundary. A policy decline can stop the application before model scoring. Interaction wording and validation are handled deterministically in `app/dialogue.py` and `app/validators.py`. New audit events retain validated values and redact invalid free text. These controls reduce exposure but cannot guarantee that every possible identifier will be recognised, and retained values may still be sensitive.

```mermaid
flowchart LR
    U([Applicant]) <--> UI["app/app.py<br/>Streamlit UI<br/>(chat, progress, summary, result)"]
    UI --> DLG["app/dialogue.py<br/>question order, branching,<br/>edit-before-submit"]
    DLG --> VAL["app/validators.py<br/>rule-based parsing<br/>'25k', '2.5 lakh', 'thirty two'"]

    subgraph DECISION["Decision boundary"]
        direction TB
        POL["app/policy.py<br/>hard rules + reason codes<br/>age 18-60, loan range, LTV, FOIR"]
        SC["app/scorer.py<br/>the only decision point"]
        PIPE["models/model.joblib<br/>DataCleaner → FeatureBuilder → LightGBM<br/>(same Pipeline as training)"]
        META["models/metadata.json<br/>binary threshold 0.07, version"]
        SHAP["src/explain.py<br/>SHAP → plain-English reasons"]
        SC --> POL
        SC --> PIPE
        SC --> META
        SC --> SHAP
    end

    DLG -- "answers on submit" --> SC
    SC -- "Result: decision, reasons" --> DLG

    DLG --> PII["app/pii.py<br/>salted hash, pincode 5600**,<br/>free-text scrub"]
    PII --> LOG["app/logger.py"]
    LOG --> DB[("logs/chatbot.db<br/>sessions + events<br/>(redaction controls)")]
    DB --> ADM["app/pages/1_Admin.py<br/>read-only dashboard"]

    style DECISION fill:#fdecea,stroke:#c0392b,stroke-width:2px
    style PII fill:#eaf6ee,stroke:#4e9f6e
```

## Checks and limitations
| Check | Evidence |
|---|---|
| Policy can stop before scoring | `tests/test_real_data.py::test_genuine_out_of_policy_age_stops_before_scoring` |
| Unexpected text is redacted in tested audit events | `tests/test_privacy_logging.py` |
| A submitted pincode is shortened in the tested log | `tests/test_real_data.py::test_real_logging_masks_pincode` |
| The chatbot completes the supplied cases | `tests/test_real_data.py::test_real_dialogue` and `test_real_ui_journeys` |
| Remaining privacy limit | Regex masking and validation cannot prove that all personal data is removed; old audit records are not rewritten |
