"""Hard lending-policy rules, applied BEFORE the model (no UI, no model).

``check(application)`` returns a list of ``PolicyHit``. A hit with outcome 'decline' ends the
application without calling the model; a 'review' hit sends it to a credit officer (the model still
scores it so the officer sees the risk). Rules that need a field the applicant has not given yet are
skipped, so the age rule can stop an application right after the first answer.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import emi  # noqa: E402

POLICY_AGE = (18, 60)              # brief: policy applies to ages 18-60
LOAN_MIN, LOAN_MAX = 15_000, 300_000   # covers the training range (INR 16,569 - 286,847)
FOIR_MAX = 0.50                    # EMI may use at most 50% of net monthly income
NO_SALARY_EMPLOYMENT = {"STU", "NONEARNMEM"}


@dataclass(frozen=True)
class PolicyHit:
    """One triggered rule: machine code, outcome, text for the customer, detail for the officer/log."""
    code: str
    outcome: str          # 'decline' or 'review'
    customer_text: str
    detail: str

    def to_dict(self) -> dict:
        """Plain dict for logging."""
        return asdict(self)


def loan_and_ltv(app: dict) -> tuple[float, float] | None:
    """Loan = price - down payment; LTV = loan / price x 100 (None until both are known)."""
    if app.get("price") is None or app.get("down_payment") is None:
        return None
    loan = float(app["price"]) - float(app["down_payment"])
    return loan, 100 * loan / float(app["price"])


def check_age(age) -> PolicyHit | None:
    """Age outside 18-60 -> decline before any other question."""
    if age is not None and not POLICY_AGE[0] <= int(age) <= POLICY_AGE[1]:
        return PolicyHit("AGE_OUT_OF_POLICY", "decline",
                         f"Our two-wheeler loans are available to applicants aged {POLICY_AGE[0]} to {POLICY_AGE[1]}. "
                         "Check the age entered; a different applicant would need their own eligibility assessment.",
                         f"age {age} outside {POLICY_AGE}")
    return None


def check(app: dict) -> list[PolicyHit]:
    """All policy rules that can be evaluated with the answers given so far."""
    hits: list[PolicyHit] = []
    age_hit = check_age(app.get("age"))
    if age_hit:
        hits.append(age_hit)
    if app.get("vehicle_known") is False:
        hits.append(PolicyHit("UNKNOWN_VEHICLE", "review",
                              "We need to confirm the price of this vehicle with the dealer.",
                              f"model {app.get('model')!r} not in the price list"))
    ll = loan_and_ltv(app)
    if ll is not None:
        loan, ltv = ll
        if loan <= 0:
            hits.append(PolicyHit("NO_LOAN_NEEDED", "decline",
                                  "Your down payment covers the full price, so no loan is needed.",
                                  f"down payment {app['down_payment']:.0f} >= price {app['price']:.0f}"))
        elif ltv > 100:
            hits.append(PolicyHit("LTV_ABOVE_100", "decline", "The loan cannot be larger than the vehicle's price.",
                                  f"LTV {ltv:.1f}%"))
        elif loan < LOAN_MIN:
            hits.append(PolicyHit("LOAN_BELOW_MIN", "decline",
                                  f"The smallest loan we offer is ₹{LOAN_MIN:,}. With this down payment you could "
                                  "pay the remaining amount directly.", f"loan {loan:.0f} < {LOAN_MIN}"))
        elif loan > LOAN_MAX:
            hits.append(PolicyHit("LOAN_ABOVE_MAX", "decline",
                                  f"The largest two-wheeler loan we offer is ₹{LOAN_MAX:,}. A larger down payment "
                                  "would bring the loan within range.", f"loan {loan:.0f} > {LOAN_MAX}"))
        emp, salary = app.get("employment"), app.get("salary")
        if emp in NO_SALARY_EMPLOYMENT:
            hits.append(PolicyHit("NO_OWN_INCOME", "review",
                                  "Your employment answer does not provide independent income for this affordability check. Further assessment would require income evidence or an "
                                  "earning co-applicant.", f"employment {emp}"))
        elif salary and loan > 0:
            foir = float(emi(loan)) / float(salary)
            if foir > FOIR_MAX:
                hits.append(PolicyHit("FOIR_ABOVE_50", "review",
                                      "The monthly instalment would be a large part of your income, so further "
                                      "affordability assessment is needed.",
                                      f"EMI {float(emi(loan)):.0f} / salary {salary:.0f} = {foir:.0%}"))
    return hits


def worst_outcome(hits: list[PolicyHit]) -> str | None:
    """'decline' if any hit declines, else 'review' if any reviews, else None."""
    outs = {h.outcome for h in hits}
    return "decline" if "decline" in outs else "review" if "review" in outs else None
