"""Replay masked supplied records through the local Streamlit application."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from real_cases import ROOT, cases

EXPECTED = {
    "approve": ("approve", 0.018585035584063922, ()),
    "decline": ("decline", 0.1765415139480126, ()),
    "approve_with_verification": ("approve", 0.04449198060965277, ("NO_OWN_INCOME",)),
}


def enter_answer(app, value):
    """Submit the active widget, including masked pincode entry."""
    if app.session_state["dialogue"].step == "pincode":
        pin = app.text_input(key="private_pincode")
        assert pin.proto.type == 1
        pin.set_value(value)
        next(button for button in app.button if button.label == "Continue").click().run()
    else:
        app.chat_input[0].set_value(value).run()
    assert not app.exception


def replay():
    from streamlit.testing.v1 import AppTest
    records = []
    for alias, answers in cases().items():
        app = AppTest.from_file(str(ROOT / "app/app.py"), default_timeout=120).run()
        for answer in answers:
            enter_answer(app, answer)
        assert app.session_state["dialogue"].state == "summary"
        assert all(answers[4] not in element.value for element in app.markdown)
        if alias == "approve":
            before = dict(app.session_state["dialogue"].answers)
            app.button(key="edit_price").click().run()
            enter_answer(app, answers[2])
            assert app.session_state["dialogue"].answers == before
        app.button(key="submit").click().run()
        assert not app.exception
        result = app.session_state["dialogue"].result
        decision, probability, codes = EXPECTED[alias]
        assert result.decision == decision
        assert math.isclose(result.probability, probability, rel_tol=0, abs_tol=1e-12)
        assert result.verification_required is bool(codes)
        assert tuple(hit["code"] for hit in result.policy_hits if hit["outcome"] == "review") == codes
        records.append({
            "case": alias, "decision": decision, "probability": result.probability,
            "source": result.source, "verification_required": bool(codes),
            "verification_codes": list(codes),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "app")]
    with TemporaryDirectory(prefix="abc-scenarios-") as directory:
        os.environ["ABC_LOG_DB"] = str(Path(directory) / "audit.db")
        os.environ["ABC_PII_SALT"] = "isolated-verification"
        records = replay()
    result = {
        "cases": records,
        "selection": "Supplied records with masked identifiers. Price and down payment reconstructed from loan amount and LTV. All source labels are APPROVED.",
        "parity": "Matches baseline captured before applicant UI changes at absolute probability tolerance 1e-12.",
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": hashlib.sha256((ROOT / "data/training_data.csv").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((ROOT / "models/model.joblib").read_bytes()).hexdigest(),
        "edit": "Re-entered the source-reconstructed price. All other answers were retained.",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = json.dumps(result, indent=2)
    (args.output_dir / "scenarios.json").write_text(output + "\n", encoding="utf-8")
    (args.output_dir / "scenario_summary.md").write_text("# Real-data scenarios\n\n```json\n" + output + "\n```\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
