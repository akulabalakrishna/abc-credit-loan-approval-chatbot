"""Day 2 cleaning module for the ABC Credit loan-approval data.

One cleaning step shared by training, the hidden test set and the chatbot:

* ``prepare_training_data`` does the row-level work that only makes sense with
  labels (drop blank rows, rows without a valid target, exact duplicates).
* ``DataCleaner`` is a scikit-learn transformer. ``fit`` learns caps, medians
  and category lists from training data only; ``transform`` applies them and
  NEVER drops rows, so every test-set ID gets a prediction.

Run from the project root to fit on the full training file, print the learned
parameters, run the 61-69 age comparison and write ``reports/data_issues.md``:
    python src/clean.py
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.utils.validation import check_is_fitted

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "training_data.csv"
REPORTS = ROOT / "reports"

ID_COL = "ID"
TARGET = "Decision"
POSITIVE = "DECLINED"
VALID_TARGETS = {"APPROVED", "DECLINED"}
NUMERIC_COLS = ["Age", "Loan_Amount", "LTV", "Net_salary"]
CATEGORICAL_COLS = [
    "Qualifications", "Employment_Type", "Gender", "Product_Code", "Resident_Type",
    "Final_Tier", "Make_Code", "Model_Description", "Model_Variant", "PAST_LOANS_ACTIVE",
]
PINCODE_COL = "Pincode"
FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS + [PINCODE_COL]
FLAG_COLS = [f"{c}_is_missing" for c in NUMERIC_COLS] + ["Age_outside_policy"]
OUTPUT_COLS = [ID_COL] + NUMERIC_COLS + FLAG_COLS + CATEGORICAL_COLS + [PINCODE_COL]

RARE_MIN = 30                    # categories with fewer training rows become OTHER
CAP_QUANTILES = (0.005, 0.995)   # outlier caps learned in fit
CAPPED_COLS = ["Loan_Amount", "Net_salary"]
POLICY_AGE = (18, 60)            # brief: policy applies to ages 18-60
PLAUSIBLE_AGE = (16, 100)        # outside this an entered age is treated as an error
MISSING, OTHER = "MISSING", "OTHER"
_NULL_TOKENS = {"", "NAN", "NONE", "NULL", "NA", "N/A", "<NA>"}


# --------------------------------------------------------------------------- #
# Stateless helpers
# --------------------------------------------------------------------------- #
def read_raw_csv(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read a CSV with every column as text so no value is silently re-typed."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def normalise_text(s: pd.Series) -> pd.Series:
    """Strip, upper-case and collapse spaces; unify '125 CC' -> '125CC'; blanks -> NA."""
    out = s.astype("string").str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    out = out.str.replace(r"(\d+)\s*CC\b", r"\1CC", regex=True)
    return out.mask(out.isin(_NULL_TOKENS))


def to_number(s: pd.Series) -> pd.Series:
    """Coerce any input to float: plain numbers, thousands separators, and numbers inside text such as
    '₹90,000', '35 yrs', '30,000/-' or '81.5 %' (the first number is used). No number -> NaN."""
    txt = s.astype("string").str.strip().str.replace(",", "", regex=False)
    num = pd.to_numeric(txt, errors="coerce")
    extracted = pd.to_numeric(txt.str.extract(r"(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")
    return num.fillna(extracted).astype("float64")


def clean_pincode(s: pd.Series) -> pd.Series:
    """Return 6-digit pincode strings; anything else becomes NA. Handles 502110.0 and ' 502110 '."""
    txt = s.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    txt = txt.str.replace(r"\D", "", regex=True)
    txt = txt.where(txt.str.len().between(1, 6)).str.zfill(6)
    return txt.where(txt.str.fullmatch(r"[1-9]\d{5}", na=False))


def coerce_frame(X) -> pd.DataFrame:
    """Return a frame with exactly the schema columns and correct dtypes.

    Accepts a DataFrame, a dict (one chatbot answer set) or a list of dicts.
    Missing columns are added as NA, extra columns are dropped (ID is kept),
    and the row index is preserved so no row can be lost.
    """
    if isinstance(X, dict):
        X = pd.DataFrame([X])
    elif not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    out = pd.DataFrame(index=X.index)
    out[ID_COL] = X[ID_COL] if ID_COL in X else pd.Series(pd.NA, index=X.index, dtype="object")
    for c in NUMERIC_COLS:
        out[c] = to_number(X[c]) if c in X else np.nan
    for c in CATEGORICAL_COLS:
        out[c] = normalise_text(X[c]) if c in X else pd.Series(pd.NA, index=X.index, dtype="string")
    out[PINCODE_COL] = clean_pincode(X[PINCODE_COL]) if PINCODE_COL in X else pd.Series(
        pd.NA, index=X.index, dtype="string")
    return out


def _invalid_to_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Turn impossible numeric values into NaN (they are recorded by the is_missing flags)."""
    df = df.copy()
    df.loc[(df.Net_salary <= 0), "Net_salary"] = np.nan                       # 0 = not reported
    df.loc[(df.LTV <= 0) | (df.LTV > 100), "LTV"] = np.nan                     # a loan needs 0 < LTV <= 100
    df.loc[(df.Loan_Amount <= 0), "Loan_Amount"] = np.nan
    df.loc[~df.Age.between(*PLAUSIBLE_AGE), "Age"] = np.nan
    return df


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class DataCleaner(BaseEstimator, TransformerMixin):
    """Learn cleaning parameters on training data; apply them without dropping rows.

    Parameters
    ----------
    rare_min : int
        Categories seen fewer than ``rare_min`` times in training map to OTHER.
    cap_quantiles : tuple(float, float)
        Lower/upper quantiles used to cap ``Loan_Amount`` and ``Net_salary``.

    Learned attributes (set in fit)
    -------------------------------
    caps_ : dict  column -> (low, high)
    medians_ : dict  column -> median used for imputation
    categories_ : dict  column -> sorted list of kept levels
    """

    def __init__(self, rare_min: int = RARE_MIN, cap_quantiles: tuple = CAP_QUANTILES):
        self.rare_min = rare_min
        self.cap_quantiles = cap_quantiles

    def fit(self, X, y=None):
        """Learn caps, medians and category lists from the training rows in X only."""
        df = _invalid_to_nan(coerce_frame(X))
        lo, hi = self.cap_quantiles
        self.caps_ = {c: (float(df[c].quantile(lo)), float(df[c].quantile(hi))) for c in CAPPED_COLS}
        for c, (a, b) in self.caps_.items():
            df[c] = df[c].clip(a, b)
        self.medians_ = {c: float(df[c].median()) for c in NUMERIC_COLS}
        self.categories_ = {}
        for c in CATEGORICAL_COLS:
            counts = df[c].value_counts(dropna=True)
            self.categories_[c] = sorted(counts[counts >= self.rare_min].index.astype(str))
        self.n_train_rows_ = int(len(df))
        return self

    def transform(self, X) -> pd.DataFrame:
        """Apply the learned cleaning. Same rows, same index, ID passed through, no NaN in features."""
        check_is_fitted(self, ["caps_", "medians_", "categories_"])
        df = _invalid_to_nan(coerce_frame(X))
        age_raw = df.Age.copy()
        for c in NUMERIC_COLS:
            df[f"{c}_is_missing"] = df[c].isna().astype("int8")
        for c, (a, b) in self.caps_.items():
            df[c] = df[c].clip(a, b)
        for c in NUMERIC_COLS:
            df[c] = df[c].fillna(self.medians_[c])
        df["Age_outside_policy"] = (~age_raw.between(*POLICY_AGE) & age_raw.notna()).astype("int8")
        for c in CATEGORICAL_COLS:
            col = df[c].astype("string")
            known = col.isin(self.categories_[c])
            df[c] = col.where(known | col.isna(), OTHER).fillna(MISSING).astype(str)
        df[PINCODE_COL] = df[PINCODE_COL].fillna(MISSING).astype(str)
        return df[OUTPUT_COLS]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Names of the columns returned by transform."""
        return np.asarray(OUTPUT_COLS, dtype=object)


def clean(X, cleaner: DataCleaner) -> pd.DataFrame:
    """Clean new applications (test set or one chatbot answer dict) with a fitted cleaner."""
    if cleaner is None:
        raise ValueError("clean() needs a DataCleaner fitted on training data.")
    return cleaner.transform(X)


# --------------------------------------------------------------------------- #
# Row-level preparation of the labelled training file
# --------------------------------------------------------------------------- #
def prepare_training_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Drop blank rows, rows without a valid target and exact duplicates (training only).

    Exact duplicates are judged on every column except ID, after type coercion,
    so '35' and 35 compare equal. Identical-feature rows with OPPOSITE labels are
    therefore kept as one APPROVED + one DECLINED row each (honest label noise).

    Returns X (coerced, with ID), y (1 = DECLINED) and a log of rows removed.
    """
    log = {"rows_in": int(len(raw))}
    text = raw.astype("string").apply(lambda s: s.str.strip())
    blank = text.isna().all(axis=1) | (text.fillna("") == "").all(axis=1)
    df = raw.loc[~blank]
    log["blank_rows_dropped"] = int(blank.sum())

    target = normalise_text(df[TARGET]) if TARGET in df else pd.Series(pd.NA, index=df.index)
    valid = target.isin(VALID_TARGETS)
    log["missing_or_invalid_target_dropped"] = int((~valid).sum())
    df, target = df.loc[valid], target.loc[valid]

    X = coerce_frame(df)
    key = X.drop(columns=[ID_COL]).assign(**{TARGET: target}).astype("string").fillna("<NA>")
    dup = key.duplicated(keep="first")
    log["exact_duplicates_dropped"] = int(dup.sum())
    # After exact de-duplication, any repeated feature row must carry a different label.
    conflict = key.loc[~dup].drop(columns=[TARGET]).duplicated(keep=False)
    log["conflicting_label_rows_kept"] = int(conflict.sum())

    X, target = X.loc[~dup], target.loc[~dup]
    y = (target == POSITIVE).astype(int).rename("y")
    log["rows_out"] = int(len(X))
    log["declined_out"] = int(y.sum())
    return X, y, log


# --------------------------------------------------------------------------- #
# Evaluation helpers (sanity check + 61-69 comparison)
# --------------------------------------------------------------------------- #
def baseline_model() -> Pipeline:
    """DataCleaner -> ordinal encoding -> HistGradientBoosting, all fitted inside each CV fold."""
    feats = NUMERIC_COLS + FLAG_COLS
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    pre = ColumnTransformer(
        [("num", "passthrough", feats), ("cat", enc, CATEGORICAL_COLS),
         ("pin", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), [PINCODE_COL])],
        verbose_feature_names_out=False,
    )
    is_cat = [False] * len(feats) + [True] * len(CATEGORICAL_COLS) + [False]
    return Pipeline([("clean", DataCleaner()), ("pre", pre),
                     ("gb", HistGradientBoostingClassifier(categorical_features=is_cat,
                                                           random_state=RANDOM_STATE))])


def cv_scores(X: pd.DataFrame, y: pd.Series, train_mask: pd.Series | None = None,
              eval_mask: pd.Series | None = None) -> dict:
    """5-fold stratified CV. Optionally train only on rows in train_mask; score on all test-fold rows
    and, separately, on test-fold rows in eval_mask."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = pd.Series(np.nan, index=X.index)
    for tr, te in cv.split(X, y):
        tr_idx = X.index[tr]
        if train_mask is not None:
            tr_idx = tr_idx[train_mask.loc[tr_idx].values]
        model = clone(baseline_model()).fit(X.loc[tr_idx], y.loc[tr_idx])
        oof.iloc[te] = model.predict_proba(X.iloc[te])[:, 1]
    res = {"roc_auc": roc_auc_score(y, oof), "pr_auc": average_precision_score(y, oof)}
    if eval_mask is not None:
        res["roc_auc_subset"] = roc_auc_score(y[eval_mask], oof[eval_mask])
    return {k: round(float(v), 4) for k, v in res.items()}


def age_policy_report(X: pd.DataFrame, y: pd.Series) -> dict:
    """Compare drop / keep / policy-rule handling of applicants aged 61-69 with real numbers."""
    over = X.Age.between(61, 69)
    rep = {
        "rows_61_69": int(over.sum()),
        "share_pct": round(float(100 * over.mean()), 2),
        "decline_rate_61_69_pct": round(float(100 * y[over].mean()), 2),
        "decline_rate_18_60_pct": round(float(100 * y[X.Age.between(18, 60)].mean()), 2),
    }
    rep["keep"] = cv_scores(X, y, eval_mask=over)
    rep["drop"] = cv_scores(X, y, train_mask=~over, eval_mask=over)
    return rep


# --------------------------------------------------------------------------- #
# Final issues table
# --------------------------------------------------------------------------- #
FIXES = {  # audit issue -> (fix implemented in clean.py, why this fix)
    "Class imbalance (accuracy misleading)": (
        "No resampling in cleaning; stratified CV, class weights and a cost-based threshold later",
        "Resampling before the split leaks; the imbalance is handled in model/threshold (Days 5-6)"),
    "Fully blank trailing row": ("`prepare_training_data` drops all-blank rows (training only)",
                                 "Carries no information; at predict time it is kept and imputed so every ID scores"),
    "Age stored as text / blank string": ("`to_number` coerces Age; blank -> NaN -> train median + `Age_is_missing`",
                                          "Explicit coercion avoids mixed str/int types that hid a duplicate on Day 1"),
    "Age outside policy 18-60": ("Kept in training; `Age_outside_policy` flag; chatbot hard rule refers ages > 60",
                                 "Real historical decisions; hidden test set may contain them (see 61-69 section)"),
    "Missing values": ("Numerics: train median + is_missing flag; categoricals: `MISSING` level",
                       "Works for every model type and keeps the missingness signal; <= 27 rows per column"),
    "Net_salary = 0": ("0 -> NaN -> median, `Net_salary_is_missing` = 1",
                       "A two-wheeler loan with zero income is unreported, not a true zero; the flag keeps the signal"),
    "Net_salary extreme outliers": ("Clip Loan_Amount and Net_salary to the 0.5/99.5 percentiles learned in fit",
                                    "Limits 980k-type values for linear models; trees unaffected; learned in fit = no leakage"),
    "LTV = 0 (impossible for a loan)": ("LTV <= 0 or > 100 -> NaN -> median, `LTV_is_missing` = 1",
                                        "A loan must finance part of the vehicle; 0 is a data-entry error"),
    "LTV > 100": ("Same rule as LTV = 0 (guard for test/chatbot input)", "None in training; guard costs nothing"),
    "Case/spacing label variants": ("`normalise_text`: strip, upper, collapse spaces, '125 CC' -> '125CC'",
                                    "Two spellings of one variant split its statistics in two"),
    "Exact duplicate rows (ignoring ID)": ("Dropped in `prepare_training_data` after type coercion",
                                           "Duplicates can sit in train and validation folds and inflate CV"),
    "Identical features with opposite labels": (
        "Kept: after de-duplication each group keeps one APPROVED + one DECLINED row",
        "Honest label noise -> model learns P(decline) ~ 0.5 there; dropping loses scarce declines; majority vote invents certainty"),
    "High-cardinality Pincode": ("Kept as validated 6-digit string; feature choice deferred to Day 4",
                                 "Single-field AUC 0.649 is real signal; encoding (prefix/target encoding) is a feature decision"),
    "High-cardinality Model_Description": ("Levels with < 30 training rows -> OTHER",
                                           "Rare levels give unstable decline rates and overfit"),
    "Rare categories (<10 rows)": ("Any level with < 30 training rows, and any unseen level -> OTHER",
                                   "30 rows ~ smallest group with a usable decline estimate; unseen values cannot crash the model"),
    "Low non-zero salary / loan >20x monthly salary": ("Kept as is (flag candidate for Day 4)",
                                                       "Could be genuine low income; no evidence it is an error"),
    "Product_Code vs Make_Code/Variant mismatch": ("Kept (1 row)", "Too small to matter; documented"),
    "Students/non-earners with salary > 50k": ("Kept (1 row)", "Too small to matter; chatbot validation warns"),
    "LTV > 95 (very high leverage)": ("Kept; candidate policy rule", "Genuine signal (19.4% vs 5.15% decline)"),
    "Implausible implied vehicle value": ("No action (ruled out)", "All implied vehicle values 50k-363k are plausible"),
    "Near-duplicates (all equal but Loan/LTV)": ("Kept", "Different loan/LTV = different applications"),
    "ID-order leakage": ("ID passed through but never used as a feature", "ID-alone AUC 0.511 = no signal; brief says reference only"),
}


def write_issues_report(log: dict, cleaner: DataCleaner, age_rep: dict, sanity: dict,
                        preserved: tuple[int, int]) -> Path:
    """Write reports/data_issues.md: Issue | Rows affected | Evidence | Fix | Why this fix."""
    audit = json.loads((REPORTS / "audit_profile.json").read_text(encoding="utf-8"))
    esc = lambda s: str(s).replace("|", "\\|")
    lines = [f"# Data issues and fixes — generated by `src/clean.py` on {date.today().isoformat()}", "",
             "| # | Issue | Rows affected | Evidence | Fix | Why this fix |", "|---|---|---|---|---|---|"]
    for i, it in enumerate(audit["issues"], 1):
        fix, why = FIXES.get(it["issue"], ("(not yet handled)", "-"))
        lines.append(f"| {i} | {esc(it['issue'])} | {it['rows']:,} | {esc(it['evidence'])} | {esc(fix)} | {esc(why)} |")

    caps = ", ".join(f"{c} [{a:,.0f}, {b:,.0f}]" for c, (a, b) in cleaner.caps_.items())
    others = {c: len(v) for c, v in cleaner.categories_.items()}
    lines += ["", "## Cleaning run (full training file)", "",
              f"- Rows: {log['rows_in']:,} in -> blank dropped {log['blank_rows_dropped']} -> invalid target dropped "
              f"{log['missing_or_invalid_target_dropped']} -> exact duplicates dropped {log['exact_duplicates_dropped']} "
              f"-> **{log['rows_out']:,} rows** ({log['declined_out']:,} DECLINED). Conflicting-label rows kept: "
              f"{log['conflicting_label_rows_kept']}.",
              f"- Learned caps: {caps}. Medians: {cleaner.medians_}.",
              f"- Kept category levels per column (rest -> OTHER): {others}.",
              f"- Test mode (no Decision column): {preserved[0]:,} rows in -> {preserved[1]:,} rows out, all IDs kept.",
              f"- Sanity check, 5-fold CV through `DataCleaner` + HistGB: ROC-AUC {sanity['roc_auc']}, "
              f"PR-AUC {sanity['pr_auc']} (Day 1 baseline without cleaning: 0.771 / 0.161).",
              "", "## Applicants aged 61-69", "",
              f"{age_rep['rows_61_69']:,} rows ({age_rep['share_pct']}%). Decline rate {age_rep['decline_rate_61_69_pct']}% "
              f"vs {age_rep['decline_rate_18_60_pct']}% for 18-60.", "",
              "| Option | Pros | Cons | Evidence |", "|---|---|---|---|",
              f"| Drop from training | Training data matches policy | Model never sees 61-69; hidden test set may contain them and they still need a prediction; loses real decisions | All-row ROC-AUC {age_rep['drop']['roc_auc']}, on 61-69 rows {age_rep['drop']['roc_auc_subset']} |",
              f"| Keep in training | Uses all history; test rows of that age are in-distribution | Model may approve applicants policy would refuse | All-row ROC-AUC {age_rep['keep']['roc_auc']}, on 61-69 rows {age_rep['keep']['roc_auc_subset']} |",
              "| **Keep + policy rule (recommended)** | Best model for scoring the test set **and** policy enforced in the chatbot: ages outside 18-60 are referred before scoring; `Age_outside_policy` flag logged | Two mechanisms to explain | Same model metrics as Keep; the rule touches "
              f"{age_rep['share_pct']}% of applicants |",
              ]
    path = REPORTS / "data_issues.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Fit on the full training file, verify row preservation, compare age options, write the report."""
    raw = read_raw_csv()
    X, y, log = prepare_training_data(raw)
    print("Training prep log:", log)

    cleaner = DataCleaner().fit(X)
    print("\nLearned caps:", cleaner.caps_)
    print("Learned medians:", cleaner.medians_)
    for c, levels in cleaner.categories_.items():
        print(f"  {c}: {len(levels)} kept levels")

    Xt = cleaner.transform(X)
    print(f"\nTransformed training frame: {Xt.shape}, NaN in features: {int(Xt.drop(columns=[ID_COL]).isna().sum().sum())}")
    print("OTHER counts:", {c: int((Xt[c] == OTHER).sum()) for c in CATEGORICAL_COLS if (Xt[c] == OTHER).any()})
    print("MISSING counts:", {c: int((Xt[c] == MISSING).sum()) for c in CATEGORICAL_COLS + [PINCODE_COL]
                              if (Xt[c] == MISSING).any()})
    print("Flags:", {c: int(Xt[c].sum()) for c in FLAG_COLS})

    test_like = raw.drop(columns=[TARGET])
    out = clean(test_like, cleaner)
    preserved = (len(test_like), len(out))
    ids_ok = out[ID_COL].astype(str).tolist() == test_like[ID_COL].astype(str).tolist()
    print(f"\nTest mode: {preserved[0]:,} rows in -> {preserved[1]:,} out; IDs identical and in order: {ids_ok}")

    print("\nSanity CV (DataCleaner + HistGB, 5-fold) ...")
    sanity = cv_scores(X, y)
    print("  ", sanity)
    print("\n61-69 age comparison (5-fold CV, drop = train without 61-69, score on all rows) ...")
    age_rep = age_policy_report(X, y)
    print("  ", age_rep)

    path = write_issues_report(log, cleaner, age_rep, sanity, preserved)
    (REPORTS / "clean_summary.json").write_text(json.dumps(
        {"log": log, "caps": cleaner.caps_, "medians": cleaner.medians_, "categories": cleaner.categories_,
         "sanity_cv": sanity, "age_policy": age_rep, "test_mode_rows": preserved}, indent=2), encoding="utf-8")
    print(f"\nWrote {path} and {REPORTS / 'clean_summary.json'}")


if __name__ == "__main__":
    main()
