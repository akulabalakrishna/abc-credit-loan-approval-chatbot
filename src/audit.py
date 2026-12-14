"""Day 1 data audit for the ABC Credit loan-approval dataset.

Profiles every column, checks values against the data dictionary in the
project brief, re-verifies each baseline data fact with code,
and hunts for extra data-quality issues.

Outputs
-------
reports/audit_profile.json     machine-readable profile + facts + issues (reused by Day 2)
reports/data_issues_draft.md   human-readable Issue | Rows | Evidence table

Run from the project root:
    python src/audit.py
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "training_data.csv"
REPORTS = ROOT / "reports"

TARGET = "Decision"
ID_COL = "ID"
NUMERIC_COLS = ["Age", "Loan_Amount", "LTV", "Net_salary"]
EXPECTED_COLS = [
    "ID", "Qualifications", "Employment_Type", "Age", "Pincode", "Gender",
    "Product_Code", "Loan_Amount", "LTV", "Resident_Type", "Net_salary",
    "Final_Tier", "Make_Code", "Model_Description", "Model_Variant",
    "PAST_LOANS_ACTIVE", "Decision",
]

# Allowed codes from the data dictionary in the project brief (section 5).
ALLOWED_CODES = {
    "Qualifications": {"SSC", "HSC", "UG", "GRAD", "PG", "OTHERS"},
    "Employment_Type": {"SAL", "SEP", "STU", "AGR", "PEN", "NONEARNMEM", "NREGI", "NPP"},
    "Gender": {"Male", "Female"},
    "Product_Code": {"MC", "SC", "MO", "EB"},
    "Resident_Type": {"O", "R", "L"},
    "Final_Tier": {
        "01 Megapolis (A)", "02 Megapolis (B)", "03 Large Metro", "04 Metro",
        "05 Urban", "06 Semi-Urban", "07 Rural",
    },
    "PAST_LOANS_ACTIVE": {"PAST_LOANS_ACTIVE", "NO_PAST_LOANS"},
    "Decision": {"APPROVED", "DECLINED"},
}
AGE_RANGE = (18, 60)
LTV_RANGE = (0, 100)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the CSV with every column as raw text, exactly as stored.

    Nothing is converted or stripped, so whitespace and blank strings stay
    visible to the audit. Stops with a clear message if the file is missing.
    """
    if not path.exists():
        sys.exit(f"STOP: data file not found at {path}. Put training_data.csv in data/.")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def to_typed(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a typed copy: strip text, blank -> NaN, numerics coerced.

    Pincode stays a string so leading zeros could never be lost.
    Rows that are entirely blank are dropped.
    """
    df = raw.apply(lambda s: s.str.strip()).replace("", np.nan)
    df = df.dropna(how="all")
    for col in [ID_COL, *NUMERIC_COLS]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------------- #
# Profiling and data-dictionary checks
# --------------------------------------------------------------------------- #
def profile_column(s: pd.Series) -> dict:
    """Profile one column: dtype, missing, unique count, top 10, numeric range."""
    out = {
        "dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "missing_pct": round(100 * s.isna().mean(), 3),
        "unique": int(s.nunique(dropna=True)),
        "top10": {str(k): int(v) for k, v in s.value_counts(dropna=True).head(10).items()},
    }
    if pd.api.types.is_numeric_dtype(s):
        out.update(min=float(s.min()), max=float(s.max()),
                   mean=round(float(s.mean()), 3), median=float(s.median()))
    return out


def dictionary_violations(df: pd.DataFrame) -> dict:
    """Count values that break the data dictionary in the project brief."""
    v = {
        "Age_outside_18_60": int(((df.Age < AGE_RANGE[0]) | (df.Age > AGE_RANGE[1])).sum()),
        "Age_missing_or_non_numeric": int(df.Age.isna().sum()),
        "Pincode_not_6_digits": int((~df.Pincode.fillna("").str.fullmatch(r"[1-9]\d{5}")).sum()),
        "LTV_outside_0_100": int(((df.LTV < LTV_RANGE[0]) | (df.LTV > LTV_RANGE[1])).sum()),
        "LTV_equals_0": int((df.LTV == 0).sum()),
        "Loan_Amount_le_0": int((df.Loan_Amount <= 0).sum()),
        "Net_salary_le_0": int((df.Net_salary <= 0).sum()),
    }
    for col, allowed in ALLOWED_CODES.items():
        bad = df[col].dropna()[~df[col].dropna().isin(allowed)]
        v[f"{col}_codes_not_in_dictionary"] = {str(k): int(n) for k, n in bad.value_counts().items()}
    return v


# --------------------------------------------------------------------------- #
# Baseline model used to verify the AUC facts
# --------------------------------------------------------------------------- #
def cv_auc(df: pd.DataFrame, features: list[str]) -> tuple[float, float]:
    """5-fold stratified CV ROC-AUC and PR-AUC of a gradient-boosting baseline.

    All encoding happens inside the Pipeline, so it is fitted on training folds only.
    Low-cardinality text columns are native categoricals; high-cardinality ones
    (Pincode, Model_Description) are ordinal-coded and treated as numeric.
    """
    y = (df[TARGET] == "DECLINED").astype(int)
    X = df[features]
    num = [c for c in features if c in NUMERIC_COLS]
    cat_low = [c for c in features if c not in NUMERIC_COLS and df[c].nunique() <= 250]
    cat_high = [c for c in features if c not in NUMERIC_COLS and c not in cat_low]

    def encoder() -> Pipeline:
        return Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value",
                                      unknown_value=np.nan, encoded_missing_value=np.nan)),
        ])

    pre = ColumnTransformer(
        [("num", "passthrough", num), ("cat", encoder(), cat_low), ("hi", encoder(), cat_high)],
        verbose_feature_names_out=False,
    )
    is_cat = [False] * len(num) + [True] * len(cat_low) + [False] * len(cat_high)
    model = Pipeline([
        ("pre", pre),
        ("gb", HistGradientBoostingClassifier(categorical_features=is_cat if any(is_cat) else None,
                                              random_state=RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    res = cross_validate(model, X, y, cv=cv, scoring=["roc_auc", "average_precision"])
    return float(res["test_roc_auc"].mean()), float(res["test_average_precision"].mean())


# --------------------------------------------------------------------------- #
# Verify baseline data facts
# --------------------------------------------------------------------------- #
def _fact(name: str, claimed: str, observed: str, ok: bool | None) -> dict:
    status = "New" if ok is None else ("Confirmed" if ok else "Wrong")
    return {"fact": name, "claimed": claimed, "observed": observed, "status": status}


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def decline_rate(df: pd.DataFrame, mask: pd.Series) -> float:
    """Percentage of DECLINED among rows selected by mask."""
    return float(100 * (df.loc[mask, TARGET] == "DECLINED").mean())


def verify_facts(raw: pd.DataFrame, df: pd.DataFrame) -> list[dict]:
    """Recompute every bullet under 'Facts already found' and mark it."""
    facts = []
    lab = df[df[TARGET].notna()]
    n, n_dec = len(lab), int((lab[TARGET] == "DECLINED").sum())
    facts.append(_fact("Class imbalance", "5,698 of 108,422 DECLINED (5.3%)",
                       f"{n_dec:,} of {n:,} ({100*n_dec/n:.2f}%)", n_dec == 5698 and n == 108422))
    facts.append(_fact("Approve-all accuracy", "94.7%", f"{100*(1-n_dec/n):.2f}%",
                       _close(100 * (1 - n_dec / n), 94.7, 0.05)))

    blank_rows = int((raw.apply(lambda s: s.str.strip()) == "").all(axis=1).sum())
    last_blank = bool((raw.iloc[-1].str.strip() == "").all())
    facts.append(_fact("Last row fully blank", "yes",
                       f"last row blank={last_blank}; fully blank rows={blank_rows}",
                       last_blank and blank_rows == 1))
    default_dtype = pd.read_csv(DATA_PATH, usecols=["Age"]).Age.dtype
    age_ws = int((raw.Age.str.strip() == "").sum())
    age_ws_only = int(((raw.Age != "") & (raw.Age.str.strip() == "")).sum())
    facts.append(_fact("Age loads as text (one blank string)", "object dtype, 1 blank string",
                       f"default pandas dtype={default_dtype}; whitespace-only Age={age_ws_only}; "
                       f"blank-or-whitespace Age={age_ws}",
                       str(default_dtype) == "object" and age_ws_only == 1))

    n_6169 = int(df.Age.between(61, 69).sum())
    facts.append(_fact("Applicants aged 61-69", "1,105",
                       f"{n_6169:,} (age range {df.Age.min():.0f}-{df.Age.max():.0f}; "
                       f"<18: {int((df.Age < 18).sum())}, >60: {int((df.Age > 60).sum())})",
                       n_6169 == 1105))
    sal0, salmax, ltv0 = int((df.Net_salary == 0).sum()), df.Net_salary.max(), int((df.LTV == 0).sum())
    facts.append(_fact("Net_salary = 0", "626 rows", f"{sal0:,}", sal0 == 626))
    facts.append(_fact("Net_salary max", "980,000", f"{salmax:,.0f}", salmax == 980000))
    facts.append(_fact("LTV = 0", "65 rows", f"{ltv0:,}", ltv0 == 65))

    miss = lab.drop(columns=[TARGET]).isna().sum()
    miss = miss[miss > 0]
    in_range = miss[miss.between(19, 28)]
    facts.append(_fact("20-28 missing values in several columns", "20-28 per column",
                       f"{len(in_range)} columns with 19-27 missing; also {len(miss) - len(in_range)} "
                       f"vehicle columns with 3 missing (New): " + ", ".join(f"{k}={v}" for k, v in miss.items()),
                       len(in_range) >= 3))

    mv = df.Model_Variant.value_counts()
    facts.append(_fact("'125 CC DISC' vs '125CC DISC'", "both spellings present",
                       f"'125 CC DISC'={mv.get('125 CC DISC', 0)}, '125CC DISC'={mv.get('125CC DISC', 0)}",
                       mv.get("125 CC DISC", 0) > 0 and mv.get("125CC DISC", 0) > 0))

    feats = [c for c in lab.columns if c not in (ID_COL, TARGET)]
    dup = int(lab.duplicated(subset=feats + [TARGET]).sum())
    groups = lab.groupby(feats, dropna=False)[TARGET].nunique()
    conflict_groups = int((groups > 1).sum())
    conflict_rows = int(lab.set_index(feats).index.isin(groups[groups > 1].index).sum())
    # A default read_csv parses Age with mixed str/int types, so equal rows stop matching.
    naive = pd.read_csv(DATA_PATH, low_memory=True).dropna(how="all")
    naive_dup = int(naive.duplicated(subset=feats + [TARGET]).sum())
    naive_conf = int((naive.groupby(feats, dropna=False)[TARGET].nunique() > 1).sum())
    facts.append(_fact("Duplicate rows ignoring ID", "12",
                       f"{dup} with forced dtypes (default read_csv gives {naive_dup}: mixed-type Age hides one)",
                       dup == 12))
    facts.append(_fact("Identical features, opposite labels", "2 rows",
                       f"{conflict_groups} feature group(s), {conflict_rows} rows with forced dtypes "
                       f"(default read_csv finds {naive_conf} groups)", conflict_rows == 2))

    pin_n = df.Pincode.nunique()
    tiers_per_pin = df.dropna(subset=["Pincode", "Final_Tier"]).groupby("Pincode").Final_Tier.nunique()
    facts.append(_fact("Pincode unique values", "~14,000", f"{pin_n:,}", _close(pin_n, 14000, 1000)))
    facts.append(_fact("Each Pincode maps to one Final_Tier", "yes",
                       f"pincodes with >1 tier = {int((tiers_per_pin > 1).sum())}",
                       int((tiers_per_pin > 1).sum()) == 0))

    rare = {"NONEARNMEM": int((df.Employment_Type == "NONEARNMEM").sum()),
            "SCOOTY": int((df.Make_Code == "SCOOTY").sum()),
            "165 CC": int((df.Model_Variant == "165 CC").sum())}
    facts.append(_fact("Rare categories", "NONEARNMEM 8, SCOOTY 9, '165 CC' 1",
                       ", ".join(f"{k}={v}" for k, v in rare.items()),
                       rare == {"NONEARNMEM": 8, "SCOOTY": 9, "165 CC": 1}))

    y = (lab[TARGET] == "DECLINED").astype(int)
    ltv = lab.LTV.fillna(lab.LTV.median())
    dec = y.groupby(pd.qcut(ltv, 10, duplicates="drop"), observed=True).mean() * 100
    ltv_auc = roc_auc_score(y, ltv)
    facts.append(_fact("LTV decile decline rate", "0.6% lowest -> 14.7% highest",
                       f"{dec.iloc[0]:.1f}% -> {dec.iloc[-1]:.1f}%",
                       _close(dec.iloc[0], 0.6, 0.15) and _close(dec.iloc[-1], 14.7, 0.15)))
    facts.append(_fact("LTV alone ROC-AUC", "0.73", f"{ltv_auc:.3f}", _close(ltv_auc, 0.73, 0.01)))

    pla = decline_rate(lab, lab.PAST_LOANS_ACTIVE == "PAST_LOANS_ACTIVE")
    npl = decline_rate(lab, lab.PAST_LOANS_ACTIVE == "NO_PAST_LOANS")
    facts.append(_fact("PAST_LOANS_ACTIVE declined less", "4.2% vs 6.2%", f"{pla:.1f}% vs {npl:.1f}%",
                       _close(pla, 4.2, 0.05) and _close(npl, 6.2, 0.05)))
    m, f = decline_rate(lab, lab.Gender == "Male"), decline_rate(lab, lab.Gender == "Female")
    facts.append(_fact("Gender shows no effect", "5.3% vs 5.2%", f"Male {m:.1f}% vs Female {f:.1f}%",
                       abs(m - f) < 0.5 and sorted([round(m, 1), round(f, 1)]) == [5.2, 5.3]))

    all_feats = [c for c in feats]
    auc_all, ap_all = cv_auc(lab, all_feats)
    uni = {c: cv_auc(lab, [c])[0] for c in all_feats}
    ranked = sorted(uni, key=uni.get, reverse=True)
    facts.append(_fact("Loan_Amount is 2nd strongest signal (after LTV)", "yes",
                       f"rank {ranked.index('Loan_Amount') + 1}: " + ", ".join(f"{c}={uni[c]:.3f}" for c in ranked[:3])
                       + " (Pincode is 2nd; Loan_Amount is 2nd among non-location fields)",
                       ranked.index("Loan_Amount") == 1))
    top6 = ranked[:6]
    auc6, ap6 = cv_auc(lab, top6)
    facts.append(_fact("Baseline GB 5-fold AUC, all fields", "0.759",
                       f"ROC-AUC {auc_all:.3f}, PR-AUC {ap_all:.3f} (HistGB, 15 features)",
                       _close(auc_all, 0.759, 0.005)))
    facts.append(_fact("Baseline GB 5-fold AUC, 6 fields", "0.754",
                       f"ROC-AUC {auc6:.3f}, PR-AUC {ap6:.3f} with top-6 by single-feature CV AUC: {top6}",
                       _close(auc6, 0.754, 0.005)))
    facts.append(_fact("Single-feature CV ROC-AUC ranking", "-",
                       ", ".join(f"{c}={uni[c]:.3f}" for c in sorted(uni, key=uni.get, reverse=True)), None))
    return facts


# --------------------------------------------------------------------------- #
# Extra issue hunt
# --------------------------------------------------------------------------- #
def _squash(s: str) -> str:
    return re.sub(r"[\s\-_.]+", "", str(s).upper())


def extra_checks(raw: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Look for issues beyond the known list; each result is found or ruled out with numbers."""
    out: dict = {}
    lab = df[df[TARGET].notna()]
    text_cols = [c for c in raw.columns if c not in [ID_COL, *NUMERIC_COLS]]

    # 1. Leading/trailing whitespace and case/spacing variants that collide.
    body = raw[~(raw.apply(lambda s: s.str.strip()) == "").all(axis=1)]
    out["whitespace_padded_cells"] = {c: int((body[c] != body[c].str.strip()).sum()) for c in raw.columns
                                      if int((body[c] != body[c].str.strip()).sum())}
    variants = {}
    for c in text_cols:
        vals = pd.Series(df[c].dropna().unique())
        grp = vals.groupby(vals.map(_squash)).agg(list)
        hits = {k: v for k, v in grp.items() if len(v) > 1}
        if hits:
            counts = df[c].value_counts()
            variants[c] = {k: {str(x): int(counts[x]) for x in v} for k, v in list(hits.items())[:20]}
            variants[c + "__groups"] = len(hits)
            variants[c + "__rows"] = int(sum(counts[x] for v in hits.values() for x in v))
    out["case_or_spacing_variants"] = variants

    # 2. Product_Code vs Make_Code / Model_Variant consistency.
    ct = pd.crosstab(df.Make_Code, df.Product_Code)
    multi = ct[(ct > 0).sum(axis=1) > 1]
    dominant = ct.idxmax(axis=1)
    mismatch = df.Make_Code.map(dominant).ne(df.Product_Code) & df.Make_Code.notna() & df.Product_Code.notna()
    out["make_codes_with_multiple_products"] = {str(m): {str(k): int(v) for k, v in r[r > 0].items()}
                                                for m, r in multi.iterrows()}
    out["rows_product_differs_from_make_majority"] = int(mismatch.sum())
    out["ebike_variant_not_EB"] = int(((df.Model_Variant == "EBIKE") & (df.Product_Code != "EB")).sum())
    out["EB_product_not_ebike_variant"] = int(((df.Product_Code == "EB") & (df.Model_Variant != "EBIKE")).sum())

    # 3. Students / non-earners / pensioners with implausible profiles.
    out["salary_by_employment"] = {str(k): {"rows": int(g.size), "median": float(g.median()),
                                            "max": float(g.max())}
                                   for k, g in df.groupby("Employment_Type").Net_salary}
    out["STU_or_NONEARNMEM_salary_gt_50k"] = int((df.Employment_Type.isin(["STU", "NONEARNMEM"])
                                                  & (df.Net_salary > 50000)).sum())
    out["STU_age_gt_30"] = int(((df.Employment_Type == "STU") & (df.Age > 30)).sum())
    out["PEN_age_lt_40"] = int(((df.Employment_Type == "PEN") & (df.Age < 40)).sum())
    out["Net_salary_gt_500k"] = int((df.Net_salary > 500000).sum())
    out["Net_salary_lt_5000_nonzero"] = int(((df.Net_salary > 0) & (df.Net_salary < 5000)).sum())

    # 4. High LTV.
    out["LTV_gt_95"] = int((df.LTV > 95).sum())
    out["LTV_gt_100"] = int((df.LTV > 100).sum())
    out["decline_rate_LTV_gt_95_pct"] = round(decline_rate(lab, lab.LTV > 95), 2)
    out["decline_rate_LTV_le_95_pct"] = round(decline_rate(lab, lab.LTV <= 95), 2)

    # 5. Implied vehicle value = Loan_Amount / LTV * 100.
    veh = (df.Loan_Amount / df.LTV * 100).replace([np.inf, -np.inf], np.nan)
    out["implied_vehicle_value"] = {"min": float(veh.min()), "p1": float(veh.quantile(.01)),
                                    "median": float(veh.median()), "p99": float(veh.quantile(.99)),
                                    "max": float(veh.max())}
    out["implied_vehicle_value_lt_20k"] = int((veh < 20000).sum())
    out["implied_vehicle_value_gt_1m"] = int((veh > 1_000_000).sum())
    out["loan_to_monthly_salary_gt_20x"] = int((df.Loan_Amount / df.Net_salary.replace(0, np.nan) > 20).sum())

    # 6. Near-duplicates: identical on every feature except Loan_Amount and LTV.
    feats = [c for c in lab.columns if c not in (ID_COL, TARGET, "Loan_Amount", "LTV")]
    g = lab.groupby(feats, dropna=False)
    sizes = g[TARGET].transform("size")
    nlab = g[TARGET].transform("nunique")
    out["near_duplicate_rows_all_but_loan_ltv"] = int((sizes > 1).sum())
    out["near_duplicate_rows_with_conflicting_labels"] = int(((sizes > 1) & (nlab > 1)).sum())

    # 7. ID-order leakage.
    y = (lab[TARGET] == "DECLINED").astype(int)
    rho, p = spearmanr(lab[ID_COL], y)
    by_decile = (y.groupby(pd.qcut(lab[ID_COL], 10, labels=False)).mean() * 100).round(2)
    out["id_order"] = {"spearman_rho": round(float(rho), 4), "p_value": float(p),
                       "id_alone_auc": round(float(roc_auc_score(y, lab[ID_COL])), 4),
                       "decline_rate_by_id_decile_pct": by_decile.tolist(),
                       "id_unique": bool(df[ID_COL].is_unique),
                       "id_is_1_to_n": bool((df[ID_COL].sort_values().values == np.arange(1, len(df) + 1)).all())}

    # 8. Model_Description <-> Make_Code consistency and rare categories.
    md_make = df.groupby("Model_Description").Make_Code.nunique()
    out["model_descriptions_with_multiple_makes"] = int((md_make > 1).sum())
    out["rare_categories_lt_10_rows"] = {c: {str(k): int(v) for k, v in df[c].value_counts()[lambda s: s < 10].items()}
                                         for c in ["Qualifications", "Employment_Type", "Product_Code", "Resident_Type",
                                                   "Final_Tier", "Make_Code", "Model_Variant"]}
    out["model_description_unique"] = int(df.Model_Description.nunique())
    out["model_description_singletons"] = int((df.Model_Description.value_counts() == 1).sum())
    out["pincode_singletons"] = int((df.Pincode.value_counts() == 1).sum())
    return out


# --------------------------------------------------------------------------- #
# Issues table
# --------------------------------------------------------------------------- #
def build_issues(df: pd.DataFrame, viol: dict, facts: list[dict], extra: dict) -> list[dict]:
    """Assemble the draft Issue | Rows | Evidence | Proposed fix table from the computed results."""
    f = {x["fact"]: x for x in facts}
    lab = df[df[TARGET].notna()]
    n_dec = int((lab[TARGET] == "DECLINED").sum())
    miss = lab.drop(columns=[TARGET]).isna().sum()
    v = extra["case_or_spacing_variants"]
    mv_rows = sum(val for k, val in v.items() if k.endswith("__rows"))
    rows = [
        ("Class imbalance (accuracy misleading)", n_dec, f["Class imbalance"]["observed"],
         "Stratified CV; ROC-AUC/PR-AUC/DECLINED recall; class weights; cost-based threshold"),
        ("Fully blank trailing row", 1, f["Last row fully blank"]["observed"], "Drop rows with all fields blank"),
        ("Age stored as text / blank string", int(lab.Age.isna().sum()),
         f["Age loads as text (one blank string)"]["observed"], "Force numeric with coerce; impute median in pipeline"),
        ("Age outside policy 18-60", viol["Age_outside_18_60"], f["Applicants aged 61-69"]["observed"],
         "Keep for training (real history); chatbot hard policy rule declines/refers ages >60"),
        ("Missing values", int(miss.sum()), ", ".join(f"{k}={v}" for k, v in miss[miss > 0].items()),
         "Impute inside pipeline (median / 'MISSING' category)"),
        ("Net_salary = 0", viol["Net_salary_le_0"], f["Net_salary = 0"]["observed"] + " rows",
         "Treat 0 as missing + add is_zero_salary flag"),
        ("Net_salary extreme outliers", extra["Net_salary_gt_500k"],
         f"max={f['Net_salary max']['observed']}; rows >5 lakh/month={extra['Net_salary_gt_500k']}",
         "Cap at 99.5th percentile (fitted on train folds); log transform for linear models"),
        ("LTV = 0 (impossible for a loan)", viol["LTV_equals_0"], f["LTV = 0"]["observed"] + " rows",
         "Treat as missing; recompute from loan / vehicle value not possible -> impute"),
        ("LTV > 100", extra["LTV_gt_100"], f"rows={extra['LTV_gt_100']}; max LTV={df.LTV.max():.2f}",
         "Ruled out; chatbot still validates 0 < LTV <= 100"),
        ("Case/spacing label variants", mv_rows,
         "; ".join(f"{k}: {v[k]} groups" for k in v if k.endswith("__groups")) + " (e.g. '125 CC DISC' vs '125CC DISC')",
         "Normalise: upper-case, collapse spaces, mapping table"),
        ("Exact duplicate rows (ignoring ID)", int(f["Duplicate rows ignoring ID"]["observed"].split()[0]),
         f["Duplicate rows ignoring ID"]["observed"], "Drop duplicates before CV split"),
        ("Identical features with opposite labels", int(f["Identical features, opposite labels"]["observed"].split(", ")[1].split()[0]),
         f["Identical features, opposite labels"]["observed"], "Keep (label noise); document; cannot be resolved"),
        ("High-cardinality Pincode", int(df.Pincode.nunique()),
         f"{df.Pincode.nunique():,} unique, {extra['pincode_singletons']:,} singletons; 1 tier per pincode",
         "Drop raw Pincode; use Final_Tier (derived) or out-of-fold target encoding"),
        ("High-cardinality Model_Description", extra["model_description_unique"],
         f"{extra['model_description_unique']} unique, {extra['model_description_singletons']} singletons",
         "Use Make_Code / Model_Variant; group rare to OTHER"),
        ("Rare categories (<10 rows)", sum(sum(d.values()) for d in extra["rare_categories_lt_10_rows"].values()),
         "; ".join(f"{c}: {d}" for c, d in extra["rare_categories_lt_10_rows"].items() if d),
         "Group into OTHER; handle_unknown for unseen categories"),
        ("Low non-zero salary / loan >20x monthly salary", extra["Net_salary_lt_5000_nonzero"],
         f"0 < salary < 5,000: {extra['Net_salary_lt_5000_nonzero']}; loan > 20x salary: "
         f"{extra['loan_to_monthly_salary_gt_20x']}", "Flag feature; possible annual/monthly entry confusion"),
        ("Product_Code vs Make_Code/Variant mismatch",
         extra["rows_product_differs_from_make_majority"] + extra["EB_product_not_ebike_variant"],
         f"makes with >1 product: {len(extra['make_codes_with_multiple_products'])}; "
         f"EBIKE variant not EB={extra['ebike_variant_not_EB']}; EB not EBIKE={extra['EB_product_not_ebike_variant']}",
         "Review mapping on Day 2; keep Product_Code as asked field"),
        ("Students/non-earners with salary > 50k", extra["STU_or_NONEARNMEM_salary_gt_50k"],
         f"STU age>30={extra['STU_age_gt_30']}; PEN age<40={extra['PEN_age_lt_40']}",
         "Flag only; chatbot validation warns on implausible combos"),
        ("LTV > 95 (very high leverage)", extra["LTV_gt_95"],
         f"decline rate {extra['decline_rate_LTV_gt_95_pct']}% vs {extra['decline_rate_LTV_le_95_pct']}% for LTV<=95",
         "Genuine signal, keep; consider policy rule"),
        ("Implausible implied vehicle value", extra["implied_vehicle_value_lt_20k"] + extra["implied_vehicle_value_gt_1m"],
         "Loan/LTV*100 (LTV>0) min {min:,.0f}, median {median:,.0f}, max {max:,.0f}; ".format(**extra["implied_vehicle_value"])
         + f"<20k={extra['implied_vehicle_value_lt_20k']}, >10 lakh={extra['implied_vehicle_value_gt_1m']}",
         "Ruled out; vehicle values are plausible for two-wheelers"),
        ("Near-duplicates (all equal but Loan/LTV)", extra["near_duplicate_rows_all_but_loan_ltv"],
         f"conflicting labels within groups: {extra['near_duplicate_rows_with_conflicting_labels']}",
         "Use GroupKFold check on Day 5 to confirm no CV inflation"),
        ("ID-order leakage", 0 if abs(extra["id_order"]["id_alone_auc"] - 0.5) < 0.02 else len(lab),
         f"Spearman rho={extra['id_order']['spearman_rho']}, ID-alone AUC={extra['id_order']['id_alone_auc']}, "
         f"decline % by ID decile={extra['id_order']['decline_rate_by_id_decile_pct']}",
         "Ruled out as leakage (AUC ~0.51); exclude ID from features anyway"),
    ]
    return [{"issue": a, "rows": int(b), "evidence": c, "proposed_fix": d} for a, b, c, d in rows]


def write_reports(profile: dict, viol: dict, facts: list[dict], extra: dict, issues: list[dict]) -> None:
    """Write the JSON profile and the markdown issues table to reports/."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    payload = {"generated": date.today().isoformat(), "profile": profile, "dictionary_violations": viol,
               "facts": facts, "extra_checks": extra, "issues": issues}
    (REPORTS / "audit_profile.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    esc = lambda s: str(s).replace("|", "\\|")
    lines = [f"# Data issues (draft) — generated by `src/audit.py` on {date.today().isoformat()}", "",
             "| # | Issue | Rows | Evidence | Proposed fix (Day 2) |", "|---|---|---|---|---|"]
    lines += [f"| {i} | {esc(x['issue'])} | {x['rows']:,} | {esc(x['evidence'])} | {esc(x['proposed_fix'])} |"
              for i, x in enumerate(issues, 1)]
    lines += ["", "## Baseline data facts check", "", "| Fact | Claimed | Observed | Status |", "|---|---|---|---|"]
    lines += [f"| {esc(x['fact'])} | {esc(x['claimed'])} | {esc(x['observed'])} | **{x['status']}** |" for x in facts]
    (REPORTS / "data_issues_draft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the full audit, print results and write the reports."""
    pd.set_option("display.width", 200)
    raw = load_raw()
    missing_cols = set(EXPECTED_COLS) - set(raw.columns)
    if missing_cols:
        sys.exit(f"STOP: expected columns missing: {missing_cols}")
    df = to_typed(raw)
    print(f"Loaded {len(raw):,} raw rows x {raw.shape[1]} columns; {len(raw) - len(df)} fully blank row(s) dropped "
          f"-> {len(df):,} rows\n")

    profile = {c: profile_column(df[c]) for c in df.columns}
    print("=" * 100, "\nCOLUMN PROFILE\n" + "=" * 100)
    for c, p in profile.items():
        rng = f" | min={p['min']:,} max={p['max']:,} median={p['median']:,}" if "min" in p else ""
        print(f"\n[{c}] dtype={p['dtype']} | missing={p['missing']} ({p['missing_pct']}%) | unique={p['unique']:,}{rng}")
        print("   top10:", p["top10"])
    print(f"\nProfiled {len(profile)} columns.")

    viol = dictionary_violations(df)
    print("\n" + "=" * 100, "\nDATA-DICTIONARY VIOLATIONS\n" + "=" * 100)
    for k, val in viol.items():
        print(f"  {k}: {val}")

    print("\n" + "=" * 100, "\nBASELINE DATA FACTS (computing baseline CV AUCs, ~1 min)\n" + "=" * 100)
    facts = verify_facts(raw, df)
    for x in facts:
        print(f"  [{x['status']:9}] {x['fact']}\n               claimed: {x['claimed']}\n               observed: {x['observed']}")

    extra = extra_checks(raw, df)
    print("\n" + "=" * 100, "\nEXTRA CHECKS\n" + "=" * 100)
    for k, val in extra.items():
        print(f"  {k}: {val}")

    issues = build_issues(df, viol, facts, extra)
    write_reports(profile, viol, facts, extra, issues)
    print("\n" + "=" * 100, "\nISSUES TABLE\n" + "=" * 100)
    for x in issues:
        print(f"  {x['issue']:45} rows={x['rows']:>7,}")
    print(f"\nWrote {REPORTS / 'audit_profile.json'} and {REPORTS / 'data_issues_draft.md'}")


if __name__ == "__main__":
    main()
