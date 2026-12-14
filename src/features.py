"""Day 4 feature engineering and the chatbot question catalog.

``FeatureBuilder`` is a scikit-learn transformer that runs AFTER ``DataCleaner``
inside a Pipeline. It turns cleaned fields into model features and, through the
``questions`` argument, keeps only the features the chatbot can actually obtain
from the questions it asks:

* vehicle model   -> Make/Product/Variant (exact lookup), engine cc, brake type,
                     BS-VI flag, electric flag, model price (lookup)
* down payment    -> with the vehicle price: loan amount, LTV, vehicle price
* monthly salary  -> salary; with the loan: loan-to-income, EMI, EMI-to-income
* pincode         -> tier rank (pincode -> Final_Tier lookup) + a pincode encoding
* age, past loans, employment, qualification, residence -> the field itself

Lookups (vehicle model -> price/attributes, pincode -> tier) are learned in
``fit`` from the training rows only, have fallbacks for unseen values and are
saved to ``models/`` for the chatbot with ``save_lookups``.

EMI ASSUMPTION: 12% p.a. reducing balance over 24 months (typical two-wheeler
NBFC terms; not in the data). At a fixed rate and tenure EMI is a constant times
the loan, so EMI-to-income is a rescaled loan-to-income and adds no ranking power
to tree models; it is kept for explanations and a possible FOIR policy rule.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.utils.validation import check_is_fitted

from clean import MISSING, OTHER, RANDOM_STATE, RARE_MIN, ROOT, DataCleaner

MODELS_DIR = ROOT / "models"

EMI_RATE_PA = 0.12    # ASSUMPTION: annual interest rate, reducing balance
EMI_TENURE_M = 24     # ASSUMPTION: tenure in months

# --------------------------------------------------------------------------- #
# Question catalog: what the chatbot asks (single source for Day 4 report + app)
# --------------------------------------------------------------------------- #
QUESTIONS: dict[str, dict] = {
    "vehicle": {
        "text": "Which vehicle model are you buying?", "raw": ["Model_Description", "Make_Code", "Product_Code",
                                                              "Model_Variant"],
        "field": "Model_Description (Make_Code, Product_Code, Model_Variant derived)",
        "input": "Text matching with suggestions for known models + 'price ≈ ₹X, accept or correct?' confirm",
        "validation": "Must match a listed model; unmatched text is re-asked; unseen categories remain supported by the prediction pipeline",
        "seconds": 17},
    "down_payment": {
        "text": "How much down payment will you pay (₹)?", "raw": ["Loan_Amount", "LTV"],
        "field": "Loan_Amount = price − down payment; LTV = loan / price × 100 (derived)",
        "input": "Number (₹)", "validation": "0 ≤ down payment < vehicle price; resulting LTV in (0, 100]",
        "seconds": 12},
    "pincode": {
        "text": "What is your residential pincode?", "raw": ["Pincode", "Final_Tier"],
        "field": "Pincode (Final_Tier derived from lookup)",
        "input": "6-digit number", "validation": r"Regex ^[1-9]\d{5}$; unseen pincode -> tier of its 3-digit area",
        "seconds": 10},
    "age": {
        "text": "What is your age (years)?", "raw": ["Age"], "field": "Age",
        "input": "Number (years)", "validation": "Integer 18-60 = policy; outside -> policy decline before scoring",
        "seconds": 8},
    "salary": {
        "text": "What is your net monthly salary / income (₹)?", "raw": ["Net_salary"], "field": "Net_salary",
        "input": "Number (₹ / month)", "validation": "1,000 to 10,00,000 per month; invalid values are re-asked; policy only",
        "seconds": 12},
    "past_loans": {
        "text": "Do you have any loan running right now?", "raw": ["PAST_LOANS_ACTIVE"], "field": "PAST_LOANS_ACTIVE",
        "input": "Yes / No buttons", "validation": "One of Y / N", "seconds": 5},
    "employment": {
        "text": "What is your employment type?", "raw": ["Employment_Type"], "field": "Employment_Type",
        "input": "Quick-reply buttons or text (8 options)", "validation": "One of the listed types", "seconds": 8},
    "qualification": {
        "text": "What is your highest qualification?", "raw": ["Qualifications"], "field": "Qualifications",
        "input": "Dropdown (7 options)", "validation": "One of the listed levels", "seconds": 8},
    "residence": {
        "text": "Is your home owned, rented, ...?", "raw": ["Resident_Type"], "field": "Resident_Type",
        "input": "Dropdown (4 options)", "validation": "One of the listed types", "seconds": 6},
    "gender": {
        "text": "(not asked: protected attribute)", "raw": ["Gender"], "field": "Gender",
        "input": "—", "validation": "—", "seconds": 5},
}
QUESTION_ORDER = list(QUESTIONS)
CANDIDATES = [q for q in QUESTION_ORDER if q != "gender"]     # Gender is never a candidate (Day 3 decision)

PIN_ENCODINGS = {"drop": [], "pin1_cat": ["pin1"], "pin3_cat": ["pin3"], "pin3_te": ["pin3_te"],
                 "pin_te": ["pin_te"]}
DEFAULT_PIN_ENCODING = "pin3_te"
TE_COLS = ["pin3_te", "pin_te"]
CAT_COLS = ["Model_Description", "veh_make", "veh_product", "veh_variant", "brake_type", "pin1", "pin3",
            "PAST_LOANS_ACTIVE", "Employment_Type", "Qualifications", "Resident_Type", "Gender"]
VEHICLE_FEATS = ["Model_Description", "veh_make", "veh_product", "veh_variant", "engine_cc", "brake_type",
                 "is_bs6", "is_electric", "model_price"]
LOAN_FEATS = ["vehicle_price", "Loan_Amount", "LTV", "Loan_Amount_is_missing", "LTV_is_missing"]
INCOME_LOAN_FEATS = ["loan_to_income", "emi", "emi_to_income"]
AGE_BINS = [-np.inf, 25, 30, 35, 40, 45, 50, 55, 60, np.inf]


# --------------------------------------------------------------------------- #
# Stateless helpers
# --------------------------------------------------------------------------- #
_CC_DIGITS = re.compile(r"\b(100|110|125|160|180|200|225|310)\b")
_CC_FAMILY = [("IQUBE", 0.0), ("RONIN", 225.0), ("RAIDER", 125.0), ("NTORQ", 125.0), ("XL", 100.0),
              ("SPORT", 110.0), ("RADEON", 110.0), ("STARCITY", 110.0), ("STAR CITY", 110.0),
              ("SCOOTY", 110.0), ("ZEST", 110.0), ("JUPITER", 110.0)]


def engine_cc(names: pd.Series) -> pd.Series:
    """Engine size in cc parsed from the model name (digits first, then model family); EV = 0, unknown = NaN."""
    s = names.astype("string").fillna("").str.upper()
    cc = pd.to_numeric(s.str.extract(_CC_DIGITS, expand=False), errors="coerce")
    for family, value in _CC_FAMILY:
        cc = cc.mask(cc.isna() & s.str.contains(family, regex=False), value)
    cc = cc.mask(s.str.contains("IQUBE", regex=False), 0.0)     # 'IQUBE S C45' etc. are electric
    return cc.astype("float64")


def brake_type(names: pd.Series) -> pd.Series:
    """DISC / DRUM / UNKNOWN from the model name (DISC wins if both appear)."""
    s = names.astype("string").fillna("").str.upper()
    return pd.Series(np.select([s.str.contains(r"\bDISC\b"), s.str.contains(r"\bDRUM\b")], ["DISC", "DRUM"],
                               "UNKNOWN"), index=names.index)


def is_bs6(names: pd.Series) -> pd.Series:
    """1 if the model name says BS-VI (BSVI / BS6 / BS-VI), else 0."""
    return names.astype("string").fillna("").str.upper().str.contains(r"BS-?VI|BS-?6").astype("int8")


def is_electric(names: pd.Series, product: pd.Series | None = None) -> pd.Series:
    """1 for electric vehicles (iQube / 'EV' in the name, or product code EB), else 0."""
    s = names.astype("string").fillna("").str.upper()
    ev = s.str.contains(r"IQUBE|\bEV\b")
    if product is not None:
        ev |= product.astype("string").fillna("").eq("EB")
    return ev.astype("int8")


def emi(principal, rate_pa: float = EMI_RATE_PA, months: int = EMI_TENURE_M):
    """Monthly instalment of a reducing-balance loan: P r (1+r)^n / ((1+r)^n - 1), r = rate_pa / 12."""
    r = rate_pa / 12
    if r == 0:
        return np.asarray(principal, float) / months
    g = (1 + r) ** months
    return np.asarray(principal, float) * r * g / (g - 1)


def tier_rank(tier: pd.Series) -> pd.Series:
    """'01 MEGAPOLIS (A)' -> 1 ... '07 RURAL' -> 7; MISSING / OTHER -> NaN."""
    return pd.to_numeric(tier.astype("string").str.extract(r"^(\d{2})", expand=False),
                         errors="coerce").astype("float64")


def _mode(s: pd.Series):
    """Most frequent value (ties -> first in sorted order)."""
    vc = s.value_counts()
    return vc.index[0] if len(vc) else np.nan


def _group_mode(keys: pd.Series, values: pd.Series) -> pd.Series:
    """Vectorised most-frequent value of ``values`` per key (fast for 14k pincodes)."""
    counts = pd.DataFrame({"k": keys.values, "v": values.values}).value_counts().reset_index(name="n")
    counts = counts.sort_values(["k", "n", "v"], ascending=[True, False, True]).drop_duplicates("k")
    return counts.set_index("k").v.rename(None).rename_axis(None)


# --------------------------------------------------------------------------- #
# Lookups (learned from training rows; saved for the chatbot)
# --------------------------------------------------------------------------- #
def build_lookups(Xc: pd.DataFrame) -> dict:
    """Vehicle and pincode lookups from DataCleaner output (training rows only, no labels used).

    Price per row = Loan_Amount / (LTV / 100), using only rows where both were reported.
    """
    known = ~Xc.Model_Description.isin([OTHER, MISSING])
    valid_price = (Xc.LTV_is_missing == 0) & (Xc.Loan_Amount_is_missing == 0)
    price = Xc.Loan_Amount / (Xc.LTV / 100)
    v = Xc.loc[known].assign(price=price.where(valid_price))
    veh = v.groupby("Model_Description").agg(
        n=("price", "size"), price=("price", "median"), make=("Make_Code", _mode),
        product=("Product_Code", _mode), variant=("Model_Variant", _mode))
    names = veh.index.to_series()
    veh["engine_cc"] = engine_cc(names)
    veh["brake_type"] = brake_type(names)
    veh["is_bs6"] = is_bs6(names)
    veh["is_electric"] = is_electric(names, veh["product"])
    veh["price"] = veh.price.round(0)

    pins = Xc.loc[(Xc.Pincode != MISSING) & ~Xc.Final_Tier.isin([OTHER, MISSING]), ["Pincode", "Final_Tier"]]
    pin_tier = _group_mode(pins.Pincode, pins.Final_Tier)
    pin3_tier = _group_mode(pins.Pincode.str[:3], pins.Final_Tier)
    return {
        "vehicle": veh,
        "overall_price": float(price.where(valid_price).median().round(0)),
        "pin_tier": pin_tier,
        "pin3_tier": pin3_tier,
        "overall_tier": str(_mode(pins.Final_Tier)),
        "n_rows": int(len(Xc)),
    }


def lookup_price(models: pd.Series, lk: dict) -> pd.Series:
    """Vehicle price for each model name; unseen model -> overall median price."""
    return models.astype(str).map(lk["vehicle"].price).astype("float64").fillna(lk["overall_price"])


def lookup_tier(pincodes: pd.Series, lk: dict) -> pd.Series:
    """Final_Tier for each pincode; unseen -> modal tier of its 3-digit area -> overall modal tier."""
    p = pincodes.astype(str)
    return p.map(lk["pin_tier"]).fillna(p.str[:3].map(lk["pin3_tier"])).fillna(lk["overall_tier"])


def save_lookups(lk: dict, out_dir: Path = MODELS_DIR, source: str = "") -> list[Path]:
    """Write models/vehicle_lookup.csv, models/pincode_tier_lookup.csv and models/lookup_meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p_veh, p_pin, p_meta = out_dir / "vehicle_lookup.csv", out_dir / "pincode_tier_lookup.csv", \
        out_dir / "lookup_meta.json"
    lk["vehicle"].rename_axis("Model_Description").to_csv(p_veh, encoding="utf-8")
    lk["pin_tier"].rename_axis("Pincode").rename("Final_Tier").to_csv(p_pin, encoding="utf-8")
    meta = {"built": date.today().isoformat(), "source": source, "n_rows": lk["n_rows"],
            "n_models": int(len(lk["vehicle"])), "n_pincodes": int(len(lk["pin_tier"])),
            "overall_price": lk["overall_price"], "overall_tier": lk["overall_tier"],
            "pin3_tier": lk["pin3_tier"].to_dict(),
            "fallbacks": {"vehicle": "unseen model -> overall median price; Make/Product/Variant -> OTHER; "
                                     "cc/brake/BS-VI/EV parsed from the typed name",
                          "pincode": "unseen pincode -> modal tier of its 3-digit area -> overall modal tier"},
            "emi_assumption": {"rate_pa": EMI_RATE_PA, "tenure_months": EMI_TENURE_M}}
    p_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return [p_veh, p_pin, p_meta]


def load_lookups(in_dir: Path = MODELS_DIR) -> dict:
    """Read the saved lookups back into the dict format used by lookup_price / lookup_tier."""
    meta = json.loads((in_dir / "lookup_meta.json").read_text(encoding="utf-8"))
    veh = pd.read_csv(in_dir / "vehicle_lookup.csv", index_col="Model_Description", encoding="utf-8")
    pin = pd.read_csv(in_dir / "pincode_tier_lookup.csv", dtype=str, encoding="utf-8")
    return {"vehicle": veh, "overall_price": meta["overall_price"],
            "pin_tier": pin.set_index("Pincode").Final_Tier, "pin3_tier": pd.Series(meta["pin3_tier"]),
            "overall_tier": meta["overall_tier"], "n_rows": meta["n_rows"]}


# --------------------------------------------------------------------------- #
# Question -> feature mapping
# --------------------------------------------------------------------------- #
def features_for(questions=None, pincode_encoding: str = DEFAULT_PIN_ENCODING) -> list[str]:
    """Model features obtainable from a set of questions (dependencies applied).

    Loan amount and LTV need both the vehicle (price) and the down payment;
    loan-to-income and EMI also need the salary.
    """
    qs = set(CANDIDATES if questions is None else questions)
    unknown = qs - set(QUESTIONS)
    if unknown:
        raise ValueError(f"Unknown question(s): {sorted(unknown)}")
    if pincode_encoding not in PIN_ENCODINGS:
        raise ValueError(f"pincode_encoding must be one of {list(PIN_ENCODINGS)}")
    has_loan = {"vehicle", "down_payment"} <= qs
    cols: list[str] = []
    for q in QUESTION_ORDER:
        if q not in qs:
            continue
        if q == "vehicle":
            cols += VEHICLE_FEATS
        elif q == "down_payment":
            cols += ["down_payment"] + (LOAN_FEATS if has_loan else [])
        elif q == "pincode":
            cols += ["tier_rank"] + PIN_ENCODINGS[pincode_encoding]
        elif q == "age":
            cols += ["Age", "age_band", "Age_outside_policy", "Age_is_missing"]
        elif q == "salary":
            cols += ["Net_salary", "Net_salary_is_missing"] + (INCOME_LOAN_FEATS if has_loan else [])
        else:
            cols += QUESTIONS[q]["raw"]
    return cols


def feature_question(col: str) -> str:
    """The question that unlocks a feature (cross features go to the later question: LTV -> down_payment,
    loan-to-income -> salary)."""
    owner = {c: "vehicle" for c in VEHICLE_FEATS}
    owner.update({c: "down_payment" for c in ["down_payment"] + LOAN_FEATS})
    owner.update({c: "pincode" for c in ["tier_rank", "pin1", "pin3"] + TE_COLS})
    owner.update({c: "age" for c in ["Age", "age_band", "Age_outside_policy", "Age_is_missing"]})
    owner.update({c: "salary" for c in ["Net_salary", "Net_salary_is_missing"] + INCOME_LOAN_FEATS})
    for q in ["past_loans", "employment", "qualification", "residence", "gender"]:
        owner.update({c: q for c in QUESTIONS[q]["raw"]})
    return owner[col]


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Engineer features from DataCleaner output and keep only those the asked questions provide.

    Parameters
    ----------
    questions : tuple of str or None
        Question keys from ``QUESTIONS`` (None = all candidates, Gender excluded).
    pincode_encoding : str
        One of ``PIN_ENCODINGS``: 'drop' (tier only), 'pin1_cat', 'pin3_cat' (rare -> OTHER),
        'pin3_te' / 'pin_te' (raw strings for an out-of-fold TargetEncoder in the next step).
    price_source : str
        'true' = price from the data (Loan_Amount / LTV); 'lookup' = the chatbot case where the
        customer accepts the model's lookup price, so loan = lookup price - down payment.
    rare_min : int
        3-digit pincode areas with fewer training rows become OTHER (pin3_cat).

    Learned attributes: lookups_, pin3_levels_, categories_, columns_.
    """

    def __init__(self, questions=None, pincode_encoding: str = DEFAULT_PIN_ENCODING,
                 price_source: str = "true", rare_min: int = RARE_MIN):
        self.questions = questions
        self.pincode_encoding = pincode_encoding
        self.price_source = price_source
        self.rare_min = rare_min

    def fit(self, X, y=None):
        """Learn lookups, 3-digit pincode levels and category levels from the training rows only."""
        self.lookups_ = build_lookups(X)
        p3 = X.Pincode.astype(str).str[:3]
        counts = p3[X.Pincode != MISSING].value_counts()
        self.pin3_levels_ = set(counts[counts >= self.rare_min].index)
        self.columns_ = features_for(self.questions, self.pincode_encoding)
        f = self._all_features(X, "true")
        self.categories_ = {c: sorted(f[c].astype(str).unique()) for c in self.columns_ if c in CAT_COLS}
        return self

    def _all_features(self, X: pd.DataFrame, price_source: str) -> pd.DataFrame:
        """Every engineered column (selection happens in transform)."""
        lk = self.lookups_
        f = pd.DataFrame(index=X.index)
        m = X.Model_Description.astype(str)
        veh = lk["vehicle"]
        f["Model_Description"] = m
        f["veh_make"] = m.map(veh["make"]).fillna(OTHER)
        f["veh_product"] = m.map(veh["product"]).fillna(OTHER)
        f["veh_variant"] = m.map(veh["variant"]).fillna(OTHER)
        f["engine_cc"] = engine_cc(m)
        f["brake_type"] = brake_type(m)
        f["is_bs6"] = is_bs6(m)
        f["is_electric"] = is_electric(m, f["veh_product"])
        f["model_price"] = lookup_price(m, lk)

        true_price = X.Loan_Amount / (X.LTV / 100)
        down = (true_price - X.Loan_Amount).clip(lower=0)            # what the customer would say
        if price_source == "lookup":
            price = f["model_price"]
            loan = (price - down).clip(lower=0.01 * price)
            ltv = (100 * loan / price).clip(1, 100)
        elif price_source == "true":
            price, loan, ltv = true_price, X.Loan_Amount, X.LTV
        else:
            raise ValueError("price_source must be 'true' or 'lookup'")
        f["down_payment"] = down
        f["vehicle_price"] = price
        f["Loan_Amount"] = loan
        f["LTV"] = ltv
        f["Loan_Amount_is_missing"] = X.Loan_Amount_is_missing
        f["LTV_is_missing"] = X.LTV_is_missing

        f["Net_salary"] = X.Net_salary
        f["Net_salary_is_missing"] = X.Net_salary_is_missing
        f["loan_to_income"] = loan / X.Net_salary
        f["emi"] = emi(loan)
        f["emi_to_income"] = f["emi"] / X.Net_salary

        pin = X.Pincode.astype(str)
        known_pin = pin != MISSING
        f["tier_rank"] = tier_rank(lookup_tier(pin, lk).where(known_pin, MISSING))
        f["pin1"] = pin.str[:1].where(known_pin, MISSING)
        p3 = pin.str[:3]
        f["pin3"] = p3.where(p3.isin(self.pin3_levels_), OTHER).where(known_pin, MISSING)
        f["pin3_te"] = p3.where(known_pin, MISSING)
        f["pin_te"] = pin

        f["Age"] = X.Age
        f["age_band"] = pd.cut(X.Age, AGE_BINS, labels=False).astype("float64")
        f["Age_outside_policy"] = X.Age_outside_policy
        f["Age_is_missing"] = X.Age_is_missing
        for c in ["PAST_LOANS_ACTIVE", "Employment_Type", "Qualifications", "Resident_Type", "Gender"]:
            f[c] = X[c].astype(str)
        return f

    def transform(self, X) -> pd.DataFrame:
        """Selected features; categoricals as pandas Categorical with the training levels (unseen -> NaN)."""
        check_is_fitted(self, ["lookups_", "columns_", "categories_"])
        f = self._all_features(X, self.price_source)[self.columns_].copy()
        for c, levels in self.categories_.items():
            vals = f[c].astype(str)
            f[c] = pd.Categorical(vals.where(vals.isin(levels)), categories=levels)
        return f

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Names of the columns returned by transform."""
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)


# --------------------------------------------------------------------------- #
# Model pipeline used for every Day 4 experiment
# --------------------------------------------------------------------------- #
LGBM_PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE,
                   verbose=-1)


def make_model_pipeline(questions=None, pincode_encoding: str = DEFAULT_PIN_ENCODING,
                        price_source: str = "true", lgbm_params: dict | None = None) -> Pipeline:
    """DataCleaner -> FeatureBuilder -> out-of-fold TargetEncoder (pincode TE variants) -> LightGBM.

    Every step is fitted inside each CV fold. TargetEncoder.fit_transform cross-fits (cv=5), so a
    training row's encoding never uses its own label.
    """
    te_cols = [c for c in features_for(questions, pincode_encoding) if c in TE_COLS]
    encode = ColumnTransformer(
        [("te", TargetEncoder(target_type="binary",
                              cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)), te_cols)],
        remainder="passthrough", verbose_feature_names_out=False).set_output(transform="pandas")
    return Pipeline([
        ("clean", DataCleaner()),
        ("features", FeatureBuilder(tuple(CANDIDATES if questions is None else questions), pincode_encoding,
                                    price_source)),
        ("encode", encode),
        ("model", LGBMClassifier(**(lgbm_params or LGBM_PARAMS))),
    ])
