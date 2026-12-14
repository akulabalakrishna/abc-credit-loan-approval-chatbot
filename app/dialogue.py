"""Conversation state machine (no Streamlit, no decision logic).

Order (Day 4 questions + two policy-only questions, Day 7 decision):
    age -> vehicle model (+ price confirm) -> down payment -> pincode -> past loans
        -> employment -> salary (skipped for STU / NONEARNMEM)
The age is checked against policy straight away so an ineligible applicant is not asked more.
After the last answer a summary is shown; any field can be edited before submit. ``submit`` hands
the answers to ``scorer.decide`` - the dialogue never decides anything itself.
"""
from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from functools import wraps

import pii
import scorer
import validators as V
from logger import NullLogger
from storage import AuditUnavailable


def audited(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if getattr(self, "pending", None):
            raise AuditUnavailable("Retry the pending audit operation first")
        snapshot = {k: copy.deepcopy(v) for k, v in vars(self).items() if k not in {"logger"}}
        self.operation_id = getattr(self, "retry_operation_id", None) or uuid.uuid4().hex
        try:
            result = method(self, *args, **kwargs)
            self.retry_operation_id = None
            return result
        except AuditUnavailable:
            operation_id = self.operation_id
            for k in list(vars(self)):
                if k not in {"logger"}:
                    delattr(self, k)
            vars(self).update(snapshot)
            self.pending = (method.__name__, args, kwargs, operation_id)
            raise
    return wrapped


QUESTIONS = {
    "age": "What is your age in years?",
    "vehicle": "Which vehicle model are you buying? (for example Raider, Jupiter 125, Apache RTR 160, XL 100, iQube)",
    "price": "The lookup estimate for the on-road price of the {model} is ₹{price:,.0f}. Reply 'ok' to use it, or type your "
             "quoted on-road price.",
    "down_payment": "How much will you pay upfront as down payment? (for example 25k or 0.3 lakh)",
    "pincode": "What is your 6-digit residential pincode?",
    "past_loans": "Do you have any loan running right now (bike, personal, gold, credit card EMI)? Yes or No.",
    "employment": "What is your employment type? " + ", ".join(V.EMPLOYMENT.values()) + ".",
    "salary": "What is your net monthly income (take-home), in rupees?",
}
ORDER = ["age", "vehicle", "price", "down_payment", "pincode", "past_loans", "employment", "salary"]
NUMBERED = [s for s in ORDER if s != "price"]          # the price confirm is part of the vehicle question
LABELS = {"age": "Age", "vehicle": "Vehicle model", "price": "Vehicle price used", "down_payment": "Down payment",
          "pincode": "Pincode", "past_loans": "Loan running now", "employment": "Employment",
          "salary": "Net monthly income"}
GREETING = ("Hello! I'm the ABC Credit two-wheeler loan assistant. I'll ask a few short questions (about 2 "
            "minutes) and give you an in-principle answer straight away.")
CONSENT = ("By continuing you agree that ABC Credit may use your answers to assess this loan application. "
           "Your answers are stored for audit with personal details masked (pincode shortened; name, phone "
           "and email kept only as one-way codes). The decision is made by our credit policy and a statistical "
           "model, not by this assistant.")


@dataclass
class Dialogue:
    """One application conversation. ``state`` is 'asking', 'summary', 'stopped' or 'done'."""
    answers: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)       # (role, text) for the chat history
    state: str = "asking"
    step: str = "age"
    editing: bool = False
    suggestions: list = field(default_factory=list)
    result: object = None
    logger: object = field(default_factory=NullLogger)
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    reasks: dict = field(default_factory=dict)
    started: float = field(default_factory=time.perf_counter)
    asked_at: float = field(default_factory=time.perf_counter)
    contact_saved: bool = False

    def __post_init__(self):
        if not self.messages:
            self.logger.start_session(self.session_id)
            self.messages = [("assistant", GREETING), ("assistant", CONSENT), ("assistant", self.prompt())]

    # ----- what to show -------------------------------------------------- #
    def steps(self) -> list[str]:
        """Questions that apply to this applicant (salary skipped for STU / NONEARNMEM)."""
        skip = {"salary"} if self.answers.get("employment") in V.NO_SALARY_EMPLOYMENT else set()
        return [s for s in ORDER if s not in skip]

    def progress(self) -> tuple[int, int]:
        """(question number, total questions) for the 'Question n of N' bar."""
        numbered = [s for s in NUMBERED if s in self.steps()]
        cur = "vehicle" if self.step == "price" else self.step
        n = numbered.index(cur) + 1 if self.state == "asking" and cur in numbered else len(numbered)
        return n, len(numbered)

    def prompt(self) -> str:
        """Question text for the current step."""
        if self.step == "price":
            return QUESTIONS["price"].format(model=self.answers["model"], price=self.answers["lookup_price"])
        return QUESTIONS[self.step]

    def options(self) -> list[str]:
        """Quick-reply buttons for the current step."""
        if self.state != "asking":
            return []
        if self.suggestions:
            return self.suggestions
        if self.step == "price":
            return ["ok"]
        if self.step == "past_loans":
            return ["Yes", "No"]
        if self.step == "employment":
            return list(V.EMPLOYMENT.values())
        return []

    def summary(self) -> list[tuple[str, str, str]]:
        """(field, label, display value) rows for the summary card."""
        a = self.answers
        rows = [("age", f"{a['age']} years"), ("vehicle", a["model"]), ("price", f"₹{a['price']:,.0f} ({a.get('price_source', 'Lookup estimate')})"),
                ("down_payment", f"₹{a['down_payment']:,.0f}"), ("pincode", a["pincode"]),
                ("past_loans", "Yes" if a["past_loans"] else "No"),
                ("employment", V.EMPLOYMENT[a["employment"]])]
        if "salary" in self.steps():
            rows.append(("salary", f"₹{a['salary']:,.0f}"))
        loan = a["price"] - a["down_payment"]
        rows.append(("loan", f"₹{loan:,.0f} ({100 * loan / a['price']:.2f}% LTV)"))
        return [(f, LABELS.get(f, "Financed amount and LTV"), v) for f, v in rows]

    # ----- what the user does -------------------------------------------- #
    @audited
    def answer(self, text: str) -> None:
        """Validate the answer to the current step; re-ask politely or move on."""
        if self.state != "asking":
            return
        self.messages.append(("user", pii.mask_answer(self.step, str(text))))
        value, error = self._validate(str(text))
        seconds = time.perf_counter() - self.asked_at
        self.logger.log_event(self.session_id, self.step, text, value, error is None, error,
                              self.reasks.get(self.step, 0), seconds, operation_id=self.operation_id)
        if error:
            self.reasks[self.step] = self.reasks.get(self.step, 0) + 1
            self.messages.append(("assistant", error))
            return
        if self.step == "price":
            self.answers["price_source"] = "Lookup estimate" if V.parse_amount(str(text)) is None else "Applicant-entered amount"
        self._store(value)
        if self.step == "age":
            r = scorer.decide({"age": value})                 # policy-only check, model not called
            if r is not None:
                self.result, self.state = r, "stopped"
                self._log_end()
                return
        self._advance()

    def edit(self, field_name: str) -> None:
        """Re-open one field from the summary."""
        self.step = field_name
        self.asked_at = time.perf_counter()
        self.state, self.editing, self.suggestions = "asking", True, []
        self.messages.append(("assistant", f"Sure, let's change your {LABELS[field_name].lower()}. " + self.prompt()))

    @audited
    def submit(self):
        """Hand the answers to the scorer (policy + model). The decision is made there, not here."""
        self.result = scorer.decide(dict(self.answers))
        self.state = "done"
        self._log_end()
        return self.result

    @audited
    def save_contact(self, name: str = "", phone: str = "", email: str = "") -> list[str]:
        """Optional follow-up details after the decision; returns error messages (empty list = saved as hashes)."""
        n, en = V.validate_name(name) if name else (None, None)
        ph, ep = V.validate_phone(phone) if phone else (None, None)
        em, ee = V.validate_email(email)
        errors = [e for e in (en, ep, ee) if e]
        if not errors and (n or ph or em):
            self.logger.log_contact(self.session_id, name=n, phone=ph, email=em)
            self.contact_saved = True
        return errors

    @audited
    def request_manual_review(self) -> None:
        """The applicant asks a person to look again (logged; no automatic change of decision)."""
        self.logger.log_manual_review(self.session_id)

    def retry_audit(self):
        name, args, kwargs, operation_id = self.pending
        self.pending = None
        self.retry_operation_id = operation_id
        return getattr(self, name)(*args, **kwargs)

    def _log_end(self) -> None:
        """Write the decision audit row (features, score, thresholds, reasons, policy hits, timings)."""
        r = self.result
        self.logger.end_session(
            self.session_id, result=r, answers=self.answers, state=self.state,
            feature_vector=getattr(r, "feature_vector", {}) if r else {},
            n_questions=sum(self.answers.get({"vehicle": "model"}.get(q, q)) is not None for q in NUMBERED),
            n_reasks=sum(self.reasks.values()), total_seconds=time.perf_counter() - self.started)

    # ----- internals ----------------------------------------------------- #
    def _validate(self, text: str):
        s, a = self.step, self.answers
        if s == "age":
            return V.validate_age(text)
        if s == "vehicle":
            if self.suggestions and text.strip() in {"1", "2", "3"} and int(text) <= len(self.suggestions):
                return self.suggestions[int(text) - 1], None
            if text in self.suggestions:
                return text, None
            model, err = V.match_vehicle(text, scorer.vehicle_models())
            self.suggestions = V.suggestions_in(err) if err else []
            return model, err
        if s == "price":
            return V.validate_price(text, a["lookup_price"])
        if s == "down_payment":
            return V.validate_down_payment(text, a["price"])
        if s == "pincode":
            return V.validate_pincode(text)
        if s == "past_loans":
            return V.validate_yes_no(text)
        if s == "employment":
            return V.validate_employment(text)
        return V.validate_salary(text)

    def _store(self, value) -> None:
        s = self.step
        if s == "vehicle":
            self.suggestions = []
            changed = value != self.answers.get("model")
            self.answers.update(model=value, vehicle_known=True, lookup_price=scorer.price_for(value))
            if changed:
                self.answers.pop("price", None)
                self.answers.pop("price_source", None)
        elif s == "price":
            self.answers["price"] = value
            if self.answers.get("down_payment") is not None and self.answers["down_payment"] >= value:
                self.answers.pop("down_payment")             # re-ask: no longer below the price
        elif s == "employment":
            self.answers["employment"] = value
            if value in V.NO_SALARY_EMPLOYMENT:
                self.answers.pop("salary", None)
        else:
            self.answers[{"vehicle": "model"}.get(s, s)] = value

    def _next_missing(self) -> str | None:
        for s in self.steps():
            key = {"vehicle": "model"}.get(s, s)
            if self.answers.get(key) is None:
                return s
        return None

    def _advance(self) -> None:
        nxt = self._next_missing()
        if nxt is None:
            self.state, self.editing = "summary", False
            self.messages.append(("assistant", "Thanks! Please check your answers below. You can edit any of them "
                                               "before submitting."))
            return
        self.step = nxt
        self.asked_at = time.perf_counter()
        self.messages.append(("assistant", self.prompt()))
