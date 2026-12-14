"""Day 9: compare the key numbers of two full runs (this repo vs a fresh copy) -> reports/reproducibility.md.

    python src/compare_runs.py <path-to-fresh-copy>

Model-quality numbers must match exactly (fixed seeds, deterministic LightGBM). Latency is reported
but not compared: it depends on whatever else the machine was doing.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def key_numbers(root: Path) -> dict:
    """The numbers the report's conclusions rest on, read from one run's saved outputs."""
    meta = json.loads((root / "models" / "metadata.json").read_text(encoding="utf-8"))
    fwd = pd.read_csv(root / "reports" / "forward_selection.csv")
    pin = pd.read_csv(root / "reports" / "pincode_encoding.csv")
    best = json.loads((root / "reports" / "best_params.json").read_text(encoding="utf-8"))
    sel = json.loads((root / "reports" / "final_selection.json").read_text(encoding="utf-8"))
    ev = meta["evaluated_model"]
    return {
        "Rows after cleaning": json.loads((root / "reports" / "clean_summary.json").read_text())["log"]["rows_out"],
        "Pincode encoding chosen": pin.loc[pin.chosen, "encoding"].iloc[0],
        "Question order (forward selection)": " > ".join(fwd.candidate),
        "CV ROC-AUC, 5 questions": round(fwd.set_index("k").loc[5, "auc_mean"], 4),
        "Optuna best trial PR-AUC": round(best["value"], 4),
        "Final model picked": sel["pick"]["name"],
        "CV ROC-AUC, tuned (80%)": round(ev["cv"]["roc_auc_mean"], 4),
        "Threshold": meta["threshold"],
        "Review band upper edge": meta["bands"]["decline_at_or_above"],
        "Pseudo-test ROC-AUC": ev["pseudo_test"]["roc_auc"],
        "Pseudo-test recall at threshold": ev["pseudo_test"]["recall"],
        "CV ROC-AUC, 100% model": meta["cv_100pct"]["roc_auc"],
    }


def main(other: str) -> int:
    """Write the comparison; exit code 1 if any model-quality number differs."""
    a, b = key_numbers(ROOT), key_numbers(Path(other))
    rows = [{"Quantity": k, "Original run": a[k], "Fresh copy": b[k], "Match": "yes" if a[k] == b[k] else "**NO**"}
            for k in a]
    df = pd.DataFrame(rows)
    ok = (df.Match == "yes").all()
    lines = [f"# Reproducibility check (Day 9, {date.today().isoformat()})", "",
             "A fresh copy of the repository (code, `data/training_data.csv`, docs and requirements only; no models, "
             "reports or split file) was rebuilt with `bash run_all.sh` (full mode, about 2 hours), using the pinned "
             "environment. Key numbers compared with the original run:", "",
             "| Quantity | Original run | Fresh copy | Match |", "|---|---|---|---|"]
    lines += [f"| {r.Quantity} | {r._2} | {r._3} | {r.Match} |" for r in df.itertuples()]
    lines += ["", f"**{'All' if ok else 'Not all'} {len(df)} quantities match.** Latency is not compared because it "
              "depends on machine load."]
    (ROOT / "reports" / "reproducibility.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.to_string(index=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
