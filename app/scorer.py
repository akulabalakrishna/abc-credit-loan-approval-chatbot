"""The ONLY place where a credit decision is made: policy rules first, then the saved model.

``decide(application)`` runs ``policy.check``; a policy decline ends there (the model is not called).
Otherwise the six raw inputs are passed to the saved Day 5/6 Pipeline (DataCleaner -> FeatureBuilder ->
LightGBM), so serving builds features exactly as training did. The probability is mapped to
Approve / Review / Decline with the thresholds frozen in models/metadata.json, and the top 3 SHAP
reasons come from the same model.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from explain import base_pipeline, reasons_from_shap  # noqa: E402
from features import load_lookups, lookup_price, lookup_tier  # noqa: E402

import policy  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"
SEVERITY = {"approve": 0, "review": 1, "decline": 2}
LOADS = {"count": 0}                       # how many times the model was loaded (tests check it is 1)
MODEL_CALLS = {"count": 0}                 # how many times the model scored an application


@dataclass
class Result:
    """Everything the UI shows and Day 8 logs about one decision."""
    decision: str                          # 'approve' | 'review' | 'decline'
    source: str                            # 'policy' | 'model' | 'policy+model'
    probability: float | None
    approve_below: float
    decline_at_or_above: float
    policy_hits: list = field(default_factory=list)
    reasons_customer: list = field(default_factory=list)
    reasons_internal: list = field(default_factory=list)
    model_input: dict = field(default_factory=dict)
    final_tier: str | None = None
    model_version: str = ""
    latency_ms: float = 0.0
    model_called: bool = False
    feature_vector: dict = field(default_factory=dict)

    verification_required: bool = False
    verification_reasons: list = field(default_factory=list)
    decision_contract: str = "binary-v2"

    def to_dict(self) -> dict:
        """Plain dict (for logs and tests)."""
        return asdict(self)


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    """Model, metadata, lookups and one SHAP explainer, loaded once per process."""
    import shap
    LOADS["count"] += 1
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    return {"model": model, "meta": meta, "lookups": load_lookups(),
            "explainer": shap.TreeExplainer(base_pipeline(model)[-1]),
            "models": sorted(load_lookups()["vehicle"].index.astype(str))}


def vehicle_models() -> list[str]:
    """Model names the chatbot can match against."""
    return load_bundle()["models"]


def price_for(model_name: str) -> float:
    """Lookup price for a model (overall median for an unknown one)."""
    return float(lookup_price(pd.Series([model_name]), load_bundle()["lookups"]).iloc[0])


def tier_for(pincode: str) -> str:
    """Final_Tier derived from the pincode lookup (for display and logs; the model derives it itself)."""
    return str(lookup_tier(pd.Series([str(pincode)]), load_bundle()["lookups"]).iloc[0])


def build_row(app: dict) -> dict:
    """The six raw inputs the saved Pipeline expects, built from the chatbot answers."""
    loan, ltv = policy.loan_and_ltv(app)
    return {"Age": int(app["age"]), "Model_Description": app["model"], "Loan_Amount": round(loan, 2),
            "LTV": round(ltv, 2), "Pincode": str(app["pincode"]),
            "PAST_LOANS_ACTIVE": "PAST_LOANS_ACTIVE" if app["past_loans"] else "NO_PAST_LOANS"}


def score_row(b: dict, X: pd.DataFrame):
    """Probability, engineered features and SHAP values, transforming the row ONCE.

    The saved model is the Day 5 Pipeline (calibration 'none' on Day 6), so the probability is the
    final estimator applied to the transformed row - identical to model.predict_proba(X). If a
    calibrated wrapper is ever deployed, its own predict_proba is used for the probability.
    """
    model = b["model"]
    pipe = base_pipeline(model)
    Z = pipe[:-1].transform(X)
    p = pipe[-1].predict_proba(Z)[0, 1] if pipe is model else model.predict_proba(X)[0, 1]
    vals = b["explainer"].shap_values(Z)
    vals = vals[1] if isinstance(vals, list) else vals
    return float(p), Z, pd.DataFrame(vals, index=Z.index, columns=Z.columns)


def feature_dict(z: pd.Series) -> dict:
    """Engineered feature values as plain JSON-able Python types."""
    out = {}
    for k, v in z.items():
        out[k] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else str(v) if not isinstance(v, (int, float)) else v)
    return out


MODEL_FIELDS = ("age", "model", "price", "down_payment", "pincode", "past_loans")


def decide(app: dict) -> Result | None:
    """Policy first, then the model. Returns None while the answers are incomplete and nothing is decided."""
    t0 = time.perf_counter()
    b = load_bundle()
    bands = b["meta"]["bands"]
    lo, hi = float(bands["approve_below"]), float(bands["decline_at_or_above"])
    hits = policy.check(app)
    base = dict(approve_below=lo, decline_at_or_above=hi, model_version=b["meta"]["model_version"],
                policy_hits=[h.to_dict() for h in hits])
    if policy.worst_outcome(hits) == "decline":
        return Result(decision="decline", source="policy", probability=None,
                      reasons_customer=[h.customer_text for h in hits if h.outcome == "decline"],
                      reasons_internal=[f"{h.code}: {h.detail}" for h in hits],
                      latency_ms=1000 * (time.perf_counter() - t0), **base)
    if any(app.get(k) is None for k in MODEL_FIELDS):
        return None
    row = build_row(app)
    X = pd.DataFrame([row])
    MODEL_CALLS["count"] += 1
    p, Z, sv = score_row(b, X)
    decision = "decline" if p >= float(b["meta"]["threshold"]) else "approve"
    policy_out = policy.worst_outcome(hits)
    verification = [h.customer_text for h in hits if h.outcome == "review"]
    direction = "strength" if decision == "approve" else "risk"
    reasons = reasons_from_shap(sv.iloc[0], 3, "customer", direction)
    return Result(verification_required=bool(verification), verification_reasons=verification, decision=decision, source="policy+model" if policy_out else "model", probability=p,
                  reasons_customer=reasons[:3], model_input=row, final_tier=tier_for(row["Pincode"]),
                  feature_vector=feature_dict(Z.iloc[0]),
                  reasons_internal=reasons_from_shap(sv.iloc[0], 3, "internal", "risk")
                  + [f"{h.code}: {h.detail}" for h in hits],
                  latency_ms=1000 * (time.perf_counter() - t0), model_called=True, **base)
