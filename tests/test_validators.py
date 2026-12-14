"""Tests for app/validators.py: natural inputs are parsed, bad inputs get a friendly re-ask."""
import pytest

import validators as V


@pytest.mark.parametrize("text,value", [
    ("25000", 25000), ("25k", 25000), ("25 K", 25000), ("2.5 lakh", 250000), ("1.2L", 120000), ("1.2 lac", 120000),
    ("₹ 45,000/-", 45000), ("Rs. 45000", 45000), ("INR 45,000", 45000), ("0.3 lakh", 30000), ("1 crore", 10_000_000),
    ("twenty five thousand", 25000), ("two lakh fifty thousand", 250000), ("2 lakh 50 thousand", 250000),
    ("one hundred twenty thousand", 120000)])
def test_parse_amount_natural_inputs(text, value):
    assert V.parse_amount(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["abc", "", "lots", "25 bananas"])
def test_parse_amount_rejects_garbage(text):
    assert V.parse_amount(text) is None


@pytest.mark.parametrize("text,age", [("32", 32), ("32 years", 32), ("thirty two", 32), ("forty", 40),
                                      ("65 yrs old", 65)])
def test_age_parsing(text, age):
    assert V.validate_age(text) == (age, None)


@pytest.mark.parametrize("text", ["abc", "150", "3", "32.5"])
def test_age_reasks_politely(text):
    value, msg = V.validate_age(text)
    assert value is None and msg and not msg[0].islower() and "age" in msg.lower()


def test_down_payment_ambiguous_small_number_is_reasked_with_a_hint():
    value, msg = V.validate_down_payment("2.5", 120000)
    assert value is None and "2,500" in msg and "2,50,000" not in msg and "250,000" in msg


def test_pincode():
    assert V.validate_pincode("560 001") == ("560001", None)
    for bad in ["56001", "060001", "abcdef", "5600011"]:
        assert V.validate_pincode(bad)[0] is None


@pytest.mark.parametrize("text,val", [("yes", True), ("Y", True), ("haan", True), ("No", False), ("nahi", False)])
def test_yes_no(text, val):
    assert V.validate_yes_no(text) == (val, None)


@pytest.mark.parametrize("text,code", [("Salaried", "SAL"), ("SAL", "SAL"), ("farmer", "AGR"), ("student", "STU"),
                                       ("Self-employed", "SEP"), ("business", "SEP"), ("Non-earning member", "NONEARNMEM"),
                                       ("retired", "PEN"), ("Non-regular income", "NREGI")])
def test_employment(text, code):
    assert V.validate_employment(text) == (code, None)


def test_vehicle_matching():
    models = ["TVS RAIDER DISC BSVI", "TVS RAIDER DISC SSE BSVI", "TVS IQUBE S", "TVS XL 100 HD ITS BSVI"]
    assert V.match_vehicle("tvs iqube s", models) == ("TVS IQUBE S", None)
    assert V.match_vehicle("iqube", models) == ("TVS IQUBE S", None)
    model, msg = V.match_vehicle("raider", models)
    assert model is None and V.suggestions_in(msg) == ["TVS RAIDER DISC BSVI", "TVS RAIDER DISC SSE BSVI"]
    assert V.match_vehicle("n", models)[0] is None


def test_price_confirm_and_salary():
    assert V.validate_price("ok", 116500) == (116500.0, None)
    assert V.validate_price("1.2 lakh", 116500) == (120000.0, None)
    assert V.validate_salary("35k") == (35000.0, None)
    assert V.validate_salary("12 lakh")[0] is None                 # probably yearly -> re-ask


@pytest.mark.parametrize("amount", ["100000", "2.5 lakh"])
def test_down_payment_at_or_above_price_recovers(amount):
    value, error = V.validate_down_payment(amount, 100000)
    assert value is None and "below" in error
    assert V.validate_down_payment("25k", 100000) == (25000.0, None)
