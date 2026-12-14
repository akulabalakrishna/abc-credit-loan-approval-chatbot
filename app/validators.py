"""Answer parsing and validation for the chatbot (pure functions, no UI, no decisions).

Every validator returns ``(value, None)`` when the answer is usable, or ``(None, message)`` with a
friendly re-ask. Natural inputs are accepted: "25k", "2.5 lakh", "1.2L", "₹45,000/-", "1 crore",
"twenty five thousand", "thirty two years".
"""
from __future__ import annotations

import difflib
import re

# Employment codes and labels exactly as defined in the project brief (docs/).
EMPLOYMENT = {"SAL": "Salaried", "SEP": "Self-employed", "AGR": "Agriculture", "STU": "Student",
              "PEN": "Pensioner", "NONEARNMEM": "Non-earning member", "NREGI": "Non-regular income",
              "NPP": "Non-permanent / probationary"}
NO_SALARY_EMPLOYMENT = {"STU", "NONEARNMEM"}

_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
          "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
          "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1_000, "k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
           "lacs": 100_000, "l": 100_000, "million": 1_000_000, "crore": 10_000_000, "crores": 10_000_000,
           "cr": 10_000_000}
_YES = {"yes", "y", "yeah", "yep", "yup", "haan", "han", "ha", "true", "sure", "i do", "running"}
_NO = {"no", "n", "nope", "nahi", "nahin", "na", "false", "none", "i don't", "i dont", "not"}


def _clean(text: str) -> str:
    """Lower-case and strip currency marks, commas, '/-' and filler words."""
    t = str(text).lower().strip()
    t = re.sub(r"(₹|\brs\b\.?|\binr\b|\brupees?\b|/-)", " ", t)
    t = t.replace(",", "")
    t = re.sub(r"\b(about|around|approx\.?|approximately|years?|yrs?|old|per month|a month|monthly)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def words_to_number(text: str) -> float | None:
    """'twenty five thousand' -> 25000, 'two lakh fifty thousand' -> 250000, 'thirty two' -> 32."""
    tokens = [w for w in re.split(r"[\s-]+", _clean(text)) if w and w != "and"]
    if not tokens:
        return None
    total, current, seen = 0.0, 0.0, False
    for w in tokens:
        if w in _UNITS:
            current += _UNITS[w]
            seen = True
        elif w in _SCALES and w not in {"k", "l", "cr"}:
            scale = _SCALES[w]
            current = max(current, 1) * scale
            if scale >= 1_000:
                total, current = total + current, 0.0
            seen = True
        else:
            return None
    return total + current if seen else None


def parse_amount(text: str) -> float | None:
    """Rupee amount from natural text; None if it cannot be read."""
    t = _clean(text)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([a-z]+)?", t)
    if m:
        num, unit = float(m.group(1)), m.group(2)
        if unit is None:
            return num
        return num * _SCALES[unit] if unit in _SCALES else None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s+(.+)", t)                     # "2 lakh 50 thousand" -> fall through
    return words_to_number(re.sub(r"(\d+(?:\.\d+)?)", lambda g: _num_to_words_token(g.group(1)), t)) if m \
        else words_to_number(t)


def _num_to_words_token(num: str) -> str:
    """Helper so mixed input like '2 lakh 50 thousand' can reuse words_to_number."""
    n = float(num)
    if n.is_integer() and 0 <= n < 100:
        inv = {v: k for k, v in _UNITS.items() if k != "fourty"}
        if int(n) in inv:
            return inv[int(n)]
        tens, ones = divmod(int(n), 10)
        return f"{inv[tens * 10]} {inv[ones]}"
    return num


def parse_int(text: str) -> int | None:
    """Whole number from digits or words ('32', '32 years', 'thirty two')."""
    v = parse_amount(text)
    return int(v) if v is not None and float(v).is_integer() else None


# --------------------------------------------------------------------------- #
# Field validators
# --------------------------------------------------------------------------- #
def validate_age(text: str):
    """Age in whole years, 16-100 (the 18-60 policy is applied separately in policy.py)."""
    v = parse_int(text)
    if v is None:
        return None, "Sorry, I didn't catch that. Please type your age in years, for example 32."
    if not 16 <= v <= 100:
        return None, f"{v} doesn't look like an age in years. Could you check and type it again?"
    return v, None


def match_vehicle(text: str, models: list[str]):
    """Match typed text to a listed model. Returns (model, None) or (None, message listing up to 3 suggestions)."""
    q = re.sub(r"\s+", " ", str(text).upper().strip())
    if len(q.replace(" ", "")) < 2:
        return None, "Please type the vehicle model, for example 'Raider' or 'Jupiter 125'."
    if q in models:
        return q, None
    tokens = q.split()
    hits = [m for m in models if all(t in m for t in tokens)]
    if len(hits) == 1:
        return hits[0], None
    if not hits and len(q) >= 3:
        hits = difflib.get_close_matches(q, models, n=3, cutoff=0.4)
    if not hits:
        return None, ("I couldn't find that model in our list. Try a shorter name such as 'Raider', 'Apache', "
                      "'Jupiter', 'XL 100' or 'iQube'.")
    hits = sorted(hits, key=lambda m: (len(m), m))[:3]
    return None, "Which one do you mean (reply 1, 2 or 3)? " + " | ".join(f"{i}. {m}" for i, m in enumerate(hits, 1))


def suggestions_in(message: str) -> list[str]:
    """Model names offered in a 'Which one do you mean?' message (so the user can reply 1/2/3)."""
    if not message.startswith("Which one"):
        return []
    return [p.split(". ", 1)[1] for p in message.split("? ", 1)[1].split(" | ")]


def validate_price(text: str, lookup_price: float):
    """'ok' accepts the lookup price; otherwise an on-road price between INR 20,000 and 5,00,000."""
    if _clean(text) in _YES | {"ok", "okay", "accept", "correct", "fine", "same"} or \
            _clean(text).startswith("accept"):
        return float(lookup_price), None
    v = parse_amount(text)
    if v is None:
        return None, "Reply 'ok' to use this price, or type your on-road price, for example 1.15 lakh."
    if not 20_000 <= v <= 500_000:
        return None, "That price looks unusual for a two-wheeler. Please type the on-road price in rupees, e.g. 115000."
    return float(v), None


def validate_down_payment(text: str, price: float):
    """Down payment in rupees: 0 <= value < vehicle price (an equal or larger value means no loan is needed)."""
    v = parse_amount(text)
    if v is None:
        return None, "Please type the down payment in rupees, for example 25000, 25k or 0.25 lakh."
    if v >= price:
        return None, "The down payment must be below the vehicle price. Enter a smaller amount or correct the price; otherwise no loan is needed."
    if v < 0:
        return None, "The down payment can't be negative. Please type the amount you will pay upfront."
    if 0 < v < 100:
        return None, (f"₹{v:g} looks very small. Did you mean ₹{v:g} thousand ({v * 1000:,.0f}) or "
                      f"₹{v:g} lakh ({v * 100000:,.0f})? Please type the full amount.")
    return float(v), None


def validate_pincode(text: str):
    """Six-digit Indian pincode that does not start with 0."""
    t = re.sub(r"\s+", "", str(text))
    if re.fullmatch(r"[1-9]\d{5}", t):
        return t, None
    return None, "Please type your 6-digit residential pincode, using six digits."


def validate_yes_no(text: str):
    """True for yes-like answers, False for no-like answers."""
    t = _clean(text)
    if t in _YES or t.startswith("yes"):
        return True, None
    if t in _NO or t.startswith("no"):
        return False, None
    return None, "Please answer Yes or No."


def validate_employment(text: str):
    """Employment code from a code, a label, or a close word ('salaried', 'student', 'farmer')."""
    t = str(text).strip().upper()
    if t in EMPLOYMENT:
        return t, None
    low = t.lower()
    for code, label in EMPLOYMENT.items():
        if low == label.lower() or low.startswith(label.lower().split()[0][:5]):
            return code, None
    alias = {"farmer": "AGR", "farming": "AGR", "business": "SEP", "self employed": "SEP", "job": "SAL",
             "salary": "SAL", "retired": "PEN", "housewife": "NONEARNMEM", "homemaker": "NONEARNMEM",
             "probation": "NPP", "contract": "NPP", "daily wage": "NREGI", "freelance": "NREGI"}
    for k, code in alias.items():
        if k in low:
            return code, None
    return None, "Please pick one: " + ", ".join(EMPLOYMENT.values()) + "."


def validate_salary(text: str):
    """Net monthly income in rupees, 1,000 to 10,00,000 (larger values are probably yearly)."""
    v = parse_amount(text)
    if v is None:
        return None, "Please type your net monthly income in rupees, for example 30000 or 30k."
    if v < 1_000:
        return None, "That looks too small for a monthly income. Please type the amount in rupees, e.g. 30000."
    if v > 1_000_000:
        return None, "That looks like a yearly figure. Please type your income per month."
    return float(v), None


# --------------------------------------------------------------------------- #
# Optional follow-up contact details (asked after the decision; stored only as salted hashes)
# --------------------------------------------------------------------------- #
def validate_name(text: str):
    """Letters, spaces, dots, apostrophes and hyphens; 2-60 characters."""
    t = re.sub(r"\s+", " ", str(text)).strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,59}", t):
        return t, None
    return None, "Please type your name using letters only."


def validate_phone(text: str):
    """Indian mobile: 10 digits starting 6-9, optional +91 / 0 prefix."""
    d = re.sub(r"\D", "", str(text))
    d = d[2:] if len(d) == 12 and d.startswith("91") else d[1:] if len(d) == 11 and d.startswith("0") else d
    if re.fullmatch(r"[6-9]\d{9}", d):
        return d, None
    return None, "Please type a 10-digit mobile number, for example 98765 43210."


def validate_email(text: str):
    """Simple email shape check (optional field: empty is allowed)."""
    t = str(text).strip()
    if t == "":
        return None, None
    if re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", t):
        return t.lower(), None
    return None, "That email address doesn't look right. Please check it, or leave it empty."
