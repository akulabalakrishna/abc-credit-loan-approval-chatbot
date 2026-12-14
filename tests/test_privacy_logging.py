"""Protect audit events when personal details are entered into the wrong field."""

import sqlite3

from dialogue import Dialogue
from logger import ChatLogger


def test_unexpected_text_is_not_written_to_audit_events(tmp_path):
    log = ChatLogger(tmp_path / "audit.db")
    log.start_session("privacy-test")
    log.log_event("privacy-test", "age", "560002", None, False,
                  "560002 is not a valid age", 0, 0.1)
    log.log_event("privacy-test", "vehicle", "Ravi Kumar", None, False,
                  "Ravi Kumar was not recognised", 0, 0.1)
    # Yes/no validation accepts a leading 'yes'; do not retain additional free text.
    log.log_event("privacy-test", "past_loans", "yes Ravi Kumar", True, True,
                  None, 0, 0.1)
    log.log_event("privacy-test", "pincode", "560002", "560002", True,
                  None, 0, 0.1)
    log.log_event("privacy-test", "salary", "1.2 lakh", 120000.0, True,
                  None, 0, 0.1)

    with sqlite3.connect(log.db_path) as con:
        rows = con.execute(
            "SELECT question_id, answer_masked, parsed_value_masked, valid, error_message "
            "FROM events ORDER BY event_id"
        ).fetchall()

    assert "560002" not in repr(rows)
    assert "Ravi Kumar" not in repr(rows)
    assert rows[0][1] == rows[1][1] == "[REDACTED: invalid input]"
    assert rows[2][1:4] == ("True", "true", 1)
    assert rows[3][1:4] == ("5600**", '"5600**"', 1)
    assert rows[4][1:4] == ("120000.0", "120000.0", 1)


def test_dialogue_redacts_wrong_field_values_in_sqlite(tmp_path, monkeypatch):
    import scorer

    log = ChatLogger(tmp_path / "dialogue.db")
    monkeypatch.setattr(scorer, "decide", lambda answers: None)
    monkeypatch.setattr(scorer, "vehicle_models", lambda: ["TVS IQUBE S"])
    dialogue = Dialogue(logger=log)
    dialogue.answer("560002")  # invalid age, but a plausible pincode
    dialogue.answer("32")
    dialogue.answer("Ravi Kumar")  # invalid vehicle, but a plausible name

    with sqlite3.connect(log.db_path) as con:
        rows = con.execute("SELECT * FROM events ORDER BY event_id").fetchall()

    assert len(rows) == 3
    assert "560002" not in repr(rows)
    assert "Ravi Kumar" not in repr(rows)

