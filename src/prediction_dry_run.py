"""Dry run of the official-prediction path on a label-free 50-row sample with injected edge cases.

    python src/prediction_dry_run.py --workdir <new or empty temp folder>

Takes 50 rows of data/training_data.csv (random_state=42), drops the Decision column and injects:
  row 0: unseen Make_Code ("ZZNEWMAKE") and unseen Model_Description
  row 1: unseen pincode (999999 - no training pincode starts with 999)
  row 2: blank Age
  row 3: LTV = 0
Then runs src/predict.py and src/validate_predictions.py exactly as the examiner-day commands do and checks:
no crash, every ID scored once in input order, schema ID, probability_declined, Decision. Writes only to --workdir.
Nothing is fitted; the frozen model is only loaded.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make_sample(path: Path) -> pd.DataFrame:
    """Write the label-free sample with the four injected edge cases; return it."""
    raw = pd.read_csv(ROOT / "data" / "training_data.csv", dtype=str, keep_default_na=False)
    raw = raw[raw["ID"].str.strip() != ""]
    s = raw.sample(50, random_state=42).drop(columns=["Decision"]).reset_index(drop=True)
    pins = set(raw["Pincode"].str.strip())
    assert not any(p.startswith("999") for p in pins), "999xxx is not unseen"
    assert "ZZNEWMAKE" not in set(raw["Make_Code"])
    s.loc[0, ["Make_Code", "Model_Description"]] = ["ZZNEWMAKE", "ZZNEWMAKE ROCKET 999CC"]
    s.loc[1, "Pincode"] = "999999"
    s.loc[2, "Age"] = ""
    s.loc[3, "LTV"] = "0"
    s.to_csv(path, index=False)
    return s


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a project script with the current interpreter; raise on a non-zero exit."""
    res = subprocess.run([sys.executable, "-B", *cmd], cwd=ROOT, capture_output=True, text=True)
    print(f"$ python -B {' '.join(cmd)}\n  exit {res.returncode}\n  {res.stdout.strip()[-600:]}")
    if res.returncode:
        print(res.stderr[-2000:])
        raise SystemExit(res.returncode)
    return res


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", required=True, type=Path)
    a = ap.parse_args()
    a.workdir.mkdir(parents=True, exist_ok=True)
    inp, out, rep = a.workdir / "sample_50_no_label.csv", a.workdir / "predictions.csv", a.workdir / "validation.json"
    sample = make_sample(inp)
    run(["src/predict.py", "--input", str(inp), "--output", str(out)])
    run(["src/validate_predictions.py", "--input", str(inp), "--output", str(out), "--report", str(rep)])
    pred = pd.read_csv(out, dtype={"ID": str})
    checks = {
        "columns": list(pred.columns),
        "schema_ok": list(pred.columns) == ["ID", "probability_declined", "Decision"],
        "rows_in": len(sample), "rows_out": len(pred),
        "all_ids_scored_in_order": pred["ID"].tolist() == sample["ID"].str.strip().tolist(),
        "probabilities_in_0_1": bool(pred["probability_declined"].between(0, 1).all()),
        "decisions": pred["Decision"].value_counts().to_dict(),
        "edge_cases": {name: pred.loc[i, ["ID", "probability_declined", "Decision"]].tolist()
                       for i, name in enumerate(["unseen Make_Code", "unseen pincode", "blank Age", "LTV = 0"])},
        "validator": json.loads(rep.read_text()),
    }
    checks["passed"] = bool(checks["schema_ok"] and checks["all_ids_scored_in_order"]
                            and checks["probabilities_in_0_1"] and checks["rows_in"] == checks["rows_out"])
    print(json.dumps(checks, indent=1, default=str))
    return checks


if __name__ == "__main__":
    main()
