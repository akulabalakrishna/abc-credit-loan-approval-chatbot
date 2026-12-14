"""Score a CSV of applications with the saved model: one output row per input application.

    python src/predict.py --input test.csv --output predictions.csv [--with-band] [--model frozen|challenger]
                          [--mode risk|accuracy]

Output columns (fixed order): ID, probability_declined, Decision
* probability_declined - model probability that the application is DECLINED (0-1, 6 decimals);
* Decision             - DECLINED if probability_declined >= the frozen threshold in models/metadata.json
                         (0.07, Day 6), else APPROVED. Model rule only: the chatbot's age policy and
                         Approve/Review/Decline bands are interaction rules and are not applied here
                         (``--with-band`` adds the band as an extra column).

--model frozen (default) uses models/model.joblib + models/metadata.json (t = 0.07). --model challenger uses the
accuracy-push challenger in models/challenger/ (src/accuracy_push.py; not used by the website) with its own OOF-chosen
risk-mode threshold from models/challenger/metadata.json.

Robust to: a missing Decision column, extra / reordered / differently-cased columns, missing columns,
Age or amounts as text, NaN / blank cells, unseen categories, a UTF-8 BOM or Windows-1252 file,
';' or tab delimiters, and blank rows (skipped and counted). Rows without an ID get "ROW_<line>".
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from clean import FEATURE_COLS, ID_COL, TARGET  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"
MODELS = {"frozen": (MODEL_PATH, META_PATH),
          "challenger": (ROOT / "models" / "challenger" / "model.joblib",
                         ROOT / "models" / "challenger" / "metadata.json")}
OUTPUT_COLS = ["ID", "probability_declined", "Decision"]
_CANON = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in [ID_COL, TARGET] + FEATURE_COLS}


def read_input(path: Path) -> pd.DataFrame:
    """Read any reasonable CSV as text: BOM / cp1252, sniffed delimiter, header names matched loosely."""
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    try:
        sep = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, skip_blank_lines=False)
    df.columns = [_CANON.get(re.sub(r"[^a-z0-9]", "", str(c).lower()), str(c).strip()) for c in df.columns]
    return df.loc[:, ~pd.Index(df.columns).duplicated()]


def load_model(which: str = "frozen"):
    """Saved Pipeline + metadata (threshold, bands, base rate); ``which`` = 'frozen' (default) or 'challenger'."""
    if which not in MODELS:
        raise ValueError(f"--model must be one of {sorted(MODELS)}")
    model_path, meta_path = MODELS[which]
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} not found; run python src/accuracy_push.py all first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return joblib.load(model_path), meta


def predict_frame(df: pd.DataFrame, model, meta: dict, with_band: bool = False,
                  threshold: float | None = None) -> tuple[pd.DataFrame, dict]:
    """Probabilities and decisions for every non-blank row; returns (output, summary)."""
    cells = df.astype(str).apply(lambda s: s.str.strip())
    blank = (cells == "").all(axis=1) | (cells.isin(["nan", "None", "NaN"]) | (cells == "")).all(axis=1)
    data = df.loc[~blank].copy()
    line_no = data.index.to_series() + 2                       # +1 header, +1 for 1-based lines
    ids = data[ID_COL].astype(str).str.strip() if ID_COL in data else pd.Series("", index=data.index)
    missing_id = ids.isin(["", "nan", "None", "NaN"])
    ids = ids.where(~missing_id, "ROW_" + line_no.astype(str))
    X = data.drop(columns=[TARGET], errors="ignore")

    base_rate = meta["training_data"]["declined_train"] / meta["training_data"]["n_train"]
    failed = 0
    try:
        p = model.predict_proba(X)[:, 1]
    except Exception:                                          # never crash: score row by row
        p = np.empty(len(X))
        for i in range(len(X)):
            try:
                p[i] = model.predict_proba(X.iloc[[i]])[0, 1]
            except Exception:
                p[i], failed = base_rate, failed + 1
    nonfinite = ~np.isfinite(p)
    failed += int(nonfinite.sum())
    p = np.where(nonfinite, base_rate, p).clip(0, 1)

    t = float(meta["threshold"] if threshold is None else threshold)
    out = pd.DataFrame({"ID": ids.values, "probability_declined": np.round(p, 6),
                        "Decision": np.where(p >= t, "DECLINED", "APPROVED")})
    if with_band:
        b = meta["bands"]
        out["Band"] = np.where(p < b["approve_below"], "APPROVE",
                               np.where(p >= b["decline_at_or_above"], "DECLINE", "REVIEW"))
    assert len(out) == len(data) and out.probability_declined.notna().all()
    summary = {"rows_in": int(len(df)), "blank_rows_skipped": int(blank.sum()), "rows_out": int(len(out)),
               "ids_generated": int(missing_id.sum()), "duplicate_ids": int(out.ID.duplicated().sum()),
               "rows_scored_with_fallback": int(failed), "threshold": t,
               "declined_share": float((out.Decision == "DECLINED").mean()) if len(out) else 0.0,
               "mean_probability": float(out.probability_declined.mean()) if len(out) else 0.0}
    return out, summary


def main(argv=None) -> dict:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="Score applications with the saved ABC Credit model")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--with-band", action="store_true", help="add the chatbot's Approve/Review/Decline band")
    ap.add_argument("--model", choices=sorted(MODELS), default="frozen",
                    help="frozen = deployed model at t = 0.07 (default); challenger = models/challenger/")
    ap.add_argument("--mode", choices=["risk", "accuracy"], default="risk",
                    help="risk = the model's recall-policy threshold (default); accuracy = its OOF accuracy-optimal "
                         "threshold t_acc (challenger only; benchmark use, catches almost no declines)")
    args = ap.parse_args(argv)
    if args.mode == "accuracy" and args.model != "challenger":
        ap.error("--mode accuracy needs --model challenger: the frozen model's OOF t_acc (0.4925) declines nobody, "
                 "i.e. it is approve-all")
    model, meta = load_model(args.model)
    threshold = float(meta["t_acc"]) if args.mode == "accuracy" else None
    out, summary = predict_frame(read_input(args.input), model, meta, args.with_band, threshold)
    summary["mode"] = args.mode
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"{args.input} -> {args.output}: {summary['rows_out']:,} rows scored "
          f"({summary['blank_rows_skipped']} blank skipped, {summary['ids_generated']} IDs generated, "
          f"{summary['rows_scored_with_fallback']} fallback) | DECLINED {100 * summary['declined_share']:.1f}% at "
          f"t={summary['threshold']} | model v{meta['model_version']}")
    return summary


if __name__ == "__main__":
    main()
