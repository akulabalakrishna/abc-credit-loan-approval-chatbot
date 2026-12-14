"""Audit logging to SQLite: one event per answer and one row per application.

Events retain validated, masked values instead of arbitrary typed text. Invalid inputs are redacted,
and an audit write failure pauses the application until the pending action is retried. Masking reduces
exposure but cannot guarantee that every possible identifier in every input will be recognised.
Schema: reports/logging_schema.md.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
import threading
from datetime import datetime, timezone
from pathlib import Path

import pii
from storage import AuditUnavailable

DB_PATH = Path(os.environ.get("ABC_LOG_DB", Path(__file__).resolve().parents[1] / "logs" / "chatbot.db"))   # tests point ABC_LOG_DB at a temp file

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id           TEXT PRIMARY KEY,
    started_at           TEXT NOT NULL,
    ended_at             TEXT,
    consent              INTEGER NOT NULL DEFAULT 0,
    state                TEXT,
    decision             TEXT,
    source               TEXT,
    model_version        TEXT,
    probability          REAL,
    approve_below        REAL,
    decline_at_or_above  REAL,
    model_input_json     TEXT,
    feature_vector_json  TEXT,
    answers_json         TEXT,
    customer_reasons_json TEXT,
    internal_reasons_json TEXT,
    policy_hits_json     TEXT,
    n_questions          INTEGER,
    n_reasks             INTEGER,
    total_seconds        REAL,
    scoring_latency_ms   REAL,
    contact_name_hash    TEXT,
    contact_phone_hash   TEXT,
    contact_email_hash   TEXT,
    manual_review_requested INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    event_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id           TEXT NOT NULL REFERENCES sessions(session_id),
    ts                   TEXT NOT NULL,
    question_id          TEXT NOT NULL,
    answer_masked        TEXT,
    parsed_value_masked  TEXT,
    valid                INTEGER NOT NULL,
    error_message        TEXT,
    reask_count          INTEGER NOT NULL,
    seconds_on_question  REAL
);
CREATE INDEX IF NOT EXISTS ix_events_session ON events(session_id);
CREATE INDEX IF NOT EXISTS ix_sessions_started ON sessions(started_at);
"""


def now() -> str:
    """UTC timestamp, ISO 8601."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def masked_answers(answers: dict) -> dict:
    """Chatbot answers with the pincode masked (other answers are model/policy inputs and kept)."""
    out = {k: v for k, v in answers.items() if k != "lookup_price"}
    if "pincode" in out:
        out["pincode"] = pii.mask_pincode(out["pincode"])
    return out


class NullLogger:
    """Does nothing; used when logging is switched off (and as the Dialogue default)."""
    errors = 0

    def start_session(self, session_id: str) -> None: ...
    def log_event(self, session_id: str, question_id: str, raw_text, parsed_value, valid: bool,
                  error_message: str | None, reask_count: int, seconds: float, operation_id=None) -> None: ...
    def end_session(self, session_id: str, **fields) -> None: ...
    def log_contact(self, session_id: str, name=None, phone=None, email=None) -> None: ...
    def log_manual_review(self, session_id: str) -> None: ...


class ChatLogger(NullLogger):
    """SQLite logger (thread-safe, WAL mode so the admin page can read while the chat writes)."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.errors = 0
        self.last_error: str | None = None
        with closing(self._connect()) as con, con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)
            for table, column in (("events", "operation_id"), ("sessions", "result_json")):
                columns = [row[1] for row in con.execute(f"PRAGMA table_info({table})")]
                if column not in columns:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {column} TEXT")
            con.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_event_operation ON events(operation_id)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5)

    def _write(self, sql: str, params: tuple) -> None:
        """Report unacknowledged writes so the dialogue can pause and retry."""
        try:
            with self._lock, closing(self._connect()) as con, con:
                con.execute(sql, params)
        except sqlite3.Error:
            self.errors += 1
            self.last_error = "Audit storage did not acknowledge the operation"
            raise AuditUnavailable(self.last_error) from None

    def start_session(self, session_id: str) -> None:
        """New application row (consent = 1: the greeting states the terms and the user continued)."""
        self._write("INSERT OR IGNORE INTO sessions (session_id, started_at, consent) VALUES (?, ?, 1)",
                    (session_id, now()))

    def log_event(self, session_id, question_id, raw_text, parsed_value, valid, error_message, reask_count,
                  seconds, operation_id=None) -> None:
        """Record the validated value, or redact invalid free text, along with its audit metadata."""
        import uuid
        operation_id = operation_id or uuid.uuid4().hex
        parsed = pii.mask_value(question_id, parsed_value) if valid else None
        # Never persist arbitrary typed text: even a valid answer can contain extra words,
        # and six digits in an amount field cannot reliably be distinguished from a pincode.
        # The validated numeric amount itself remains in the audit record as a required input.
        answer = str(parsed) if valid and parsed is not None else "[REDACTED: invalid input]"
        error = "Input not accepted; please retry." if error_message else None
        self._write("INSERT INTO events (session_id, ts, question_id, answer_masked, parsed_value_masked, valid, "
                    "error_message, reask_count, seconds_on_question, operation_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(operation_id) DO NOTHING",
                    (session_id, now(), question_id, answer,
                     None if parsed is None else json.dumps(parsed, default=str), int(bool(valid)),
                     error, int(reask_count), round(float(seconds), 3), operation_id))

    def end_session(self, session_id: str, result=None, answers: dict | None = None, state: str = "done",
                    feature_vector: dict | None = None, n_questions: int = 0, n_reasks: int = 0,
                    total_seconds: float = 0.0) -> None:
        """Decision audit: features, model version, probability, thresholds, decision, reasons, policy hits."""
        r = result.to_dict() if result is not None else {}
        mi = dict(r.get("model_input") or {})
        if "Pincode" in mi:
            mi["Pincode"] = pii.mask_pincode(mi["Pincode"])
        dump = lambda x: json.dumps(x, default=str, ensure_ascii=False)
        self._write(
            "UPDATE sessions SET ended_at=?, state=?, decision=?, source=?, model_version=?, probability=?, "
            "approve_below=?, decline_at_or_above=?, model_input_json=?, feature_vector_json=?, answers_json=?, "
            "customer_reasons_json=?, internal_reasons_json=?, policy_hits_json=?, n_questions=?, n_reasks=?, "
            "total_seconds=?, scoring_latency_ms=? WHERE session_id=?",
            (now(), state, r.get("decision"), r.get("source"), r.get("model_version"), r.get("probability"),
             r.get("approve_below"), r.get("decline_at_or_above"), dump(mi), dump(feature_vector or {}),
             dump(masked_answers(answers or {})), dump(r.get("reasons_customer", [])),
             dump([pii.scrub(x) for x in r.get("reasons_internal", [])]), dump(r.get("policy_hits", [])),
             n_questions, n_reasks, round(total_seconds, 2), r.get("latency_ms"), session_id))

    def log_contact(self, session_id: str, name=None, phone=None, email=None) -> None:
        """Follow-up contact details, stored only as salted hashes."""
        self._write("UPDATE sessions SET contact_name_hash=COALESCE(?, contact_name_hash), "
                    "contact_phone_hash=COALESCE(?, contact_phone_hash), "
                    "contact_email_hash=COALESCE(?, contact_email_hash) WHERE session_id=?",
                    (pii.hash_pii(name, "name"), pii.hash_pii(phone, "phone"), pii.hash_pii(email, "email"),
                     session_id))

    def log_manual_review(self, session_id: str) -> None:
        """The applicant asked for a manual review after a decline."""
        self._write("UPDATE sessions SET manual_review_requested=1 WHERE session_id=?", (session_id,))


def _read(query, db_path):
    import pandas as pd
    if not Path(db_path).exists(): return pd.DataFrame()
    with closing(sqlite3.connect(db_path)) as con: return pd.read_sql_query(query,con)
def read_sessions(db_path=DB_PATH,limit=None):
    return _read('SELECT * FROM sessions ORDER BY started_at DESC'+(f' LIMIT {int(limit)}' if limit else ''),db_path)
def read_events(db_path=DB_PATH):
    return _read('SELECT * FROM events ORDER BY event_id',db_path)
