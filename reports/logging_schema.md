# Audit log schema (Day 8)

The audit log is the SQLite database `logs/chatbot.db`, written by `app/logger.py`. It is git-ignored, and tests redirect it with `ABC_LOG_DB`. WAL mode lets the admin page read while the chat writes.

Audit events store validated values instead of arbitrary typed text. Invalid input text and its
potentially identifying validation message are replaced with generic placeholders. Masking reduces
exposure but does not guarantee that every possible identifier will be recognised; retained amounts,
age and other fields can still be sensitive when combined.

## Masking rules
| Data | Rule | Example |
|---|---|---|
| Name, phone, email (optional follow-up contact) | Salted SHA-256, first 16 hex characters. The value is normalised first (email lower-cased, phone reduced to its last 10 digits). The salt comes from `ABC_PII_SALT` or `logs/.pii_salt` and is never stored in the DB. | `sha256:3f9a…` |
| Pincode | First 4 digits kept. The model itself only uses 3. | `[private source value]` → `[prefix]**` |
| Unexpected free-text answers | Arbitrary typed text is not persisted in events. Invalid entries are redacted; accepted entries retain the validated value. | `[REDACTED: invalid input]` |
| Recognised PAN, Aadhaar, phone, email or self-introduced name in supported text | Pattern-based scrub; it cannot identify every possible name or identifier | `[PAN]`, `[AADHAAR]`, `[PHONE]`, `[EMAIL]` |
| Age, amounts, salary, vehicle, yes/no answers | Validated values are kept for the audit; they may still be sensitive | `40`, `30000` |

## `sessions` (one row per application)
| Column | Type | Source / meaning |
|---|---|---|
| `session_id` | TEXT PK | Random uuid4 hex (not derived from the person) |
| `started_at`, `ended_at` | TEXT | UTC ISO-8601 |
| `consent` | INTEGER | 1: the consent line was shown and the applicant continued |
| `state` | TEXT | `done` (submitted) or `stopped` (policy stop after the age answer) |
| `decision` | TEXT | `approve` or `decline`, as set by `scorer.decide`. Earlier logs may contain `review` |
| `source` | TEXT | `policy`, `model` or `policy+model` |
| `model_version` | TEXT | From `models/metadata.json` (currently 1.2.0) |
| `probability` | REAL | Model probability of DECLINED (NULL if a policy rule stopped it before the model) |
| `approve_below`, `decline_at_or_above` | REAL | Historical bands recorded for reference. The current binary model cut-off is 0.07. |
| `model_input_json` | TEXT | The 6 raw model inputs, with the pincode masked |
| `feature_vector_json` | TEXT | The 22 engineered features the model saw (pin3, LTV, loan, vehicle attributes…) |
| `answers_json` | TEXT | All parsed answers (pincode masked) |
| `customer_reasons_json` | TEXT | The 3 reasons shown to the applicant |
| `internal_reasons_json` | TEXT | SHAP groups in log-odds plus policy details (scrubbed) |
| `policy_hits_json` | TEXT | Reason codes, outcome and detail of every triggered policy rule |
| `n_questions`, `n_reasks` | INTEGER | Questions answered and total re-asks |
| `total_seconds` | REAL | From the greeting to the decision |
| `scoring_latency_ms` | REAL | Time inside `scorer.decide` |
| `contact_name_hash`, `contact_phone_hash`, `contact_email_hash` | TEXT | Salted hashes (optional follow-up) |
| `manual_review_requested` | INTEGER | The applicant pressed "Request a manual review" |

## `events` (one row per answer, including invalid ones)
| Column | Type | Meaning |
|---|---|---|
| `event_id` | INTEGER PK | Auto-increment |
| `operation_id` | TEXT UNIQUE | De-duplicates a retried audit event |
| `session_id` | TEXT FK | → `sessions` |
| `ts` | TEXT | UTC ISO-8601 |
| `question_id` | TEXT | `age`, `vehicle`, `price`, `down_payment`, `pincode`, `past_loans`, `employment`, `salary` |
| `answer_masked` | TEXT | Validated, masked value; invalid input text is redacted |
| `parsed_value_masked` | TEXT | JSON of the validated value (pincode masked); NULL if invalid |
| `valid` | INTEGER | 1 if accepted, 0 if re-asked |
| `error_message` | TEXT | Generic validation-failure message; the original re-ask is not persisted |
| `reask_count` | INTEGER | Re-asks of this question before this answer |
| `seconds_on_question` | REAL | From the question being shown to this answer |

## Audit coverage ("log every input, answer, feature value and model score")
| Requirement | Where |
|---|---|
| Inputs | `sessions.model_input_json`, `sessions.answers_json` |
| Answers | `events.answer_masked`, `events.parsed_value_masked` |
| Feature values | `sessions.feature_vector_json` |
| Model score | `sessions.probability`, plus the thresholds, decision and model version |
| 100% of sessions | A row is created when the chat opens (`start_session`) and completed on every decision, policy stops included |
| Privacy tests | `tests/test_privacy_logging.py` checks invalid and extra text entered into the wrong fields |

The event changes apply to new entries; existing audit records are not rewritten.
