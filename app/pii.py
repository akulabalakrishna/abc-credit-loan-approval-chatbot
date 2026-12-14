"""PII protection: salted hashing, pincode masking and free-text scrubbing.

Rules (Day 8 decision):
* name, phone, email   -> salted SHA-256 ("sha256:<16 hex>"), linkable for follow-up, not reversible;
* pincode              -> first 4 digits kept (six digits -> masked prefix); the model only uses 3 digits;
* PAN, Aadhaar, phone, email, pincode, "my name is ..." inside any free text -> placeholders;
* age, amounts, salary -> kept (model / policy inputs that must be auditable; not identifying alone).
The salt comes from ABC_PII_SALT or a random file logs/.pii_salt (git-ignored) and is never logged.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
from functools import lru_cache
from pathlib import Path

AMOUNT_QUESTIONS = {"age", "price", "down_payment", "salary"}
SALT_FILE = Path(__file__).resolve().parents[1] / "logs" / ".pii_salt"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)")
PAN_RE = re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b")
AADHAAR_RE = re.compile(r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PINCODE_RE = re.compile(r"(?<!\d)([1-9]\d{3})\s?(\d{2})(?!\d)")
NAME_RE = re.compile(r"\b(my name is|i am|i'm|this is|name[:\s]+)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
                     re.IGNORECASE)


@lru_cache(maxsize=1)
def get_salt() -> bytes:
    """Salt from the environment, else a random one created once in logs/.pii_salt."""
    env = os.environ.get("ABC_PII_SALT")
    if env:
        return env.encode()
    SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not SALT_FILE.exists():
        SALT_FILE.write_text(secrets.token_hex(32), encoding="utf-8")
    return SALT_FILE.read_text(encoding="utf-8").strip().encode()


def normalise(value: str, kind: str) -> str:
    """Canonical form before hashing, so 'A@B.com ' and 'a@b.com' (or +91 98... and 98...) match."""
    v = str(value).strip()
    if kind == "email":
        return v.lower()
    if kind == "phone":
        return re.sub(r"\D", "", v)[-10:]
    return re.sub(r"\s+", " ", v).lower()


def hash_pii(value: str | None, kind: str) -> str | None:
    """Salted SHA-256 of a direct identifier ('name', 'phone', 'email'); None stays None."""
    if value is None or str(value).strip() == "":
        return None
    digest = hashlib.sha256(get_salt() + kind.encode() + b"|" + normalise(value, kind).encode()).hexdigest()
    return "sha256:" + digest[:16]


def mask_pincode(pincode) -> str | None:
    """Mask a six-digit pincode (None stays None)."""
    if pincode is None:
        return None
    p = re.sub(r"\D", "", str(pincode))
    return p[:4] + "**" if len(p) >= 4 else "****"


def scrub(text, pincodes: bool = True) -> str:
    """Replace emails, phones, Aadhaar, PAN, pincodes and self-introduced names in free text.

    pincodes=False keeps 6-digit numbers (used for rupee-amount answers such as 150000).
    """
    if text is None:
        return ""
    t = str(text)
    t = EMAIL_RE.sub("[EMAIL]", t)
    t = AADHAAR_RE.sub("[AADHAAR]", t)
    t = PHONE_RE.sub("[PHONE]", t)
    t = PAN_RE.sub("[PAN]", t)
    if pincodes:
        t = PINCODE_RE.sub(lambda m: m.group(1) + "**", t)
    t = NAME_RE.sub(lambda m: f"{m.group(1)} [NAME]", t)
    return t


def mask_answer(question_id: str, text) -> str:
    """Masked form of a raw chat answer for the events log."""
    if question_id == "pincode":
        digits = re.sub(r"\D", "", str(text))
        return mask_pincode(digits) if len(digits) == 6 else scrub(text)
    if question_id in {"contact_name", "contact_phone", "contact_email"}:
        return "[REDACTED]"
    return scrub(text, pincodes=question_id not in AMOUNT_QUESTIONS)


def mask_value(question_id: str, value):
    """Masked form of a parsed value for the logs."""
    if question_id == "pincode":
        return mask_pincode(value)
    if question_id in {"contact_name", "contact_phone", "contact_email"}:
        return hash_pii(value, question_id.split("_")[1])
    return value
