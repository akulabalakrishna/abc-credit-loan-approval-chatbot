"""Day 6: SHAP-based reasons for a single application, in plain English.

The deployed model may be a ``CalibratedClassifierCV`` around the Day 5 pipeline. Calibration is a
monotone map of the LightGBM score, so the reasons are computed from the LightGBM inside it
(TreeSHAP on log-odds): the order of contributions is the same as for the calibrated probability.

Contributions are summed per *reason group* (several engineered features come from one question)
and only groups the customer can act on are shown to customers. Age and location contributions are
kept for the internal log and the credit officer, never shown to the applicant.

    CLI example loads the verified source-backed Approve case.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from clean import ROOT

MODEL_PATH = ROOT / "models" / "model.joblib"

# Feature -> reason group. Every model feature must appear exactly once (checked in tests).
GROUP_OF = {
    "LTV": "ltv", "down_payment": "ltv", "vehicle_price": "ltv", "LTV_is_missing": "ltv",
    "Loan_Amount": "loan", "Loan_Amount_is_missing": "loan",
    "Model_Description": "vehicle", "veh_make": "vehicle", "veh_product": "vehicle", "veh_variant": "vehicle",
    "engine_cc": "vehicle", "brake_type": "vehicle", "is_bs6": "vehicle", "is_electric": "vehicle",
    "model_price": "vehicle",
    "PAST_LOANS_ACTIVE": "credit_history",
    "pin3": "location", "tier_rank": "location", "pin1": "location", "pin3_te": "location", "pin_te": "location",
    "Age": "age", "age_band": "age", "Age_outside_policy": "age", "Age_is_missing": "age",
}
CUSTOMER_GROUPS = ["ltv", "loan", "vehicle", "credit_history"]        # actionable / product factors only

# Customer wording: (raises risk, lowers risk). No feature names, no jargon, no protected attributes.
CUSTOMER_TEXT = {
    "ltv": ("The loan covers a high share of the vehicle's price; a larger down payment would help.",
            "Your down payment covers a good share of the vehicle's price."),
    "loan": ("The loan amount is large compared with loans we usually approve.",
             "The loan amount is moderate compared with loans we usually approve."),
    "vehicle": ("Similar applications for this vehicle model were historically declined more often.",
                "Similar applications for this vehicle model were historically approved more often."),
    "credit_history": ("Your answer about having no active loan contributes to the model score; repayment history was not collected.",
                       "Your active-loan answer contributes favourably to the model score; it does not verify repayment history."),
}
NEUTRAL_TEXT = "Your overall application profile compared with similar past applications."
# Distinct fillers when fewer than n actionable factors point the requested way (never repeat a sentence).
NEUTRAL_FILL = [NEUTRAL_TEXT,
                "How applications with similar details have been assessed before.",
                "The combination of loan details you provided."]

# Internal wording for the officer / log (may mention location and age).
INTERNAL_TEXT = {
    "ltv": "LTV / down payment", "loan": "Loan amount", "vehicle": "Vehicle model",
    "credit_history": "Past loans active", "location": "Location (pincode area / tier)", "age": "Age",
}


def base_pipeline(model):
    """The fitted Day 5 pipeline inside a (possibly) calibrated model."""
    if hasattr(model, "calibrated_classifiers_"):
        return model.calibrated_classifiers_[0].estimator
    return model


@lru_cache(maxsize=2)
def _load(path: str):
    """Load the deployed model and build one TreeExplainer for it (cached)."""
    import shap
    model = joblib.load(path)
    pipe = base_pipeline(model)
    return model, pipe, shap.TreeExplainer(pipe[-1])


def shap_frame(model, X: pd.DataFrame, explainer=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(transformed features Z, SHAP values per feature in log-odds) for raw applications X."""
    import shap
    pipe = base_pipeline(model)
    Z = pipe[:-1].transform(X)
    explainer = explainer or shap.TreeExplainer(pipe[-1])
    vals = explainer.shap_values(Z)
    vals = vals[1] if isinstance(vals, list) else vals
    return Z, pd.DataFrame(vals, index=Z.index, columns=Z.columns)


def group_contributions(shap_row: pd.Series) -> pd.Series:
    """Sum SHAP values per reason group, sorted by size (largest first)."""
    return shap_row.groupby(shap_row.index.map(GROUP_OF)).sum().sort_values(ascending=False)


def reasons_from_shap(shap_row: pd.Series, n: int = 3, audience: str = "customer",
                      direction: str = "risk") -> list[str]:
    """Top-n reasons from one row of SHAP values.

    direction='risk' lists factors that raised the risk score (used for Decline / Review);
    direction='strength' lists factors that lowered it (used for Approve). For customers only
    actionable groups are used and the list is padded with a neutral sentence if needed.
    """
    g = group_contributions(shap_row)
    if direction == "strength":
        g = -g.sort_values()
    g = g[g > 0]
    if audience == "customer":
        g = g[g.index.isin(CUSTOMER_GROUPS)]
        idx = 0 if direction == "risk" else 1
        out = [CUSTOMER_TEXT[k][idx] for k in g.index[:n]]
        return out + NEUTRAL_FILL[:n - len(out)]
    sign = "+" if direction == "risk" else "-"
    return [f"{INTERNAL_TEXT[k]} ({sign}{v:.2f} log-odds)" for k, v in g.head(n).items()]


def explain(applicant: dict, n: int = 3, audience: str = "customer", direction: str = "risk",
            model_path: Path = MODEL_PATH) -> list[str]:
    """Top-n plain-English reasons for one application (a dict of the chatbot's raw answers)."""
    model, pipe, explainer = _load(str(model_path))
    _, sv = shap_frame(model, pd.DataFrame([applicant]), explainer)
    return reasons_from_shap(sv.iloc[0], n, audience, direction)


def explain_detail(applicant: dict, model_path: Path = MODEL_PATH) -> dict:
    """Everything the app logs: probability, per-group contributions and both reason lists."""
    model, pipe, explainer = _load(str(model_path))
    X = pd.DataFrame([applicant])
    _, sv = shap_frame(model, X, explainer)
    g = group_contributions(sv.iloc[0])
    return {"probability": float(model.predict_proba(X)[0, 1]),
            "group_contributions": {k: round(float(v), 4) for k, v in g.items()},
            "customer_reasons_risk": reasons_from_shap(sv.iloc[0], 3, "customer", "risk"),
            "customer_reasons_strength": reasons_from_shap(sv.iloc[0], 3, "customer", "strength"),
            "internal_reasons": reasons_from_shap(sv.iloc[0], 3, "internal", "risk")}


if __name__ == "__main__":
    from real_cases import cases
    import scorer
    from dialogue import Dialogue
    d=Dialogue()
    for answer in cases()['approve']: d.answer(answer)
    print(d.submit().decision)
