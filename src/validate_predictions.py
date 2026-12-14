"""Validate ordered one-output-per-eligible-input mapping without changing predictions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd
from predict import read_input, OUTPUT_COLS

def validate(input_path: Path, output_path: Path) -> dict:
    """Check IDs, row multiplicities and values for the project's provisional schema.

    Missing IDs follow predict.py's ROW_<CSV record index + 2> convention, not physical
    line numbers when quoted fields contain newlines. Duplicates are preserved, not dropped.
    """
    frame = read_input(input_path)
    cells = frame.astype(str).apply(lambda col: col.str.strip())
    blank = (cells.isin(["", "nan", "None", "NaN"])).all(axis=1)
    data = frame.loc[~blank]
    ids = data["ID"].astype(str).str.strip() if "ID" in data else pd.Series("", index=data.index)
    missing = ids.isin(["", "nan", "None", "NaN"])
    expected = ids.where(~missing, "ROW_" + (data.index.to_series() + 2).astype(str))
    out = pd.read_csv(output_path, dtype={"ID": str}, keep_default_na=False)
    assert list(out.columns) == OUTPUT_COLS, "Confirm official schema; provisional columns differ"
    assert len(out) == len(data), "Output count differs from nonblank input count"
    assert out.ID.tolist() == expected.tolist(), "Ordered IDs differ (including duplicate multiplicities)"
    probability = pd.to_numeric(out.probability_declined, errors="coerce")
    assert probability.between(0, 1).all(), "Invalid probability"
    assert out.Decision.isin(["APPROVED", "DECLINED"]).all(), "Invalid binary decision"
    # Six-decimal exports can round a score immediately below 0.07 to 0.07.
    clear = (probability - 0.07).abs() > 0.0000005
    assert ((probability[clear] >= 0.07) == (out.Decision[clear] == "DECLINED")).all()
    existing = set(ids[~missing])
    generated = expected[missing]
    collisions = sorted(set(generated) & existing)
    return {"rows_in": len(frame), "blank_rows_skipped": int(blank.sum()), "rows_out": len(out),
            "ids_generated": int(missing.sum()), "duplicate_ids": int(expected.duplicated().sum()),
            "generated_id_collisions": collisions, "ordered_mapping_verified": True,
            "near_threshold_rounding_rows": int((~clear).sum()),
            "official_ready": False,
            "note": "Provisional project format only; official input/schema must be confirmed. Resolve generated-ID collisions before official submission."}

def main():
    """Write a machine-readable reconciliation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = validate(args.input, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["generated_id_collisions"]:
        raise SystemExit("Generated-ID collision: resolve using official instructions before submission")

if __name__ == "__main__":
    main()
