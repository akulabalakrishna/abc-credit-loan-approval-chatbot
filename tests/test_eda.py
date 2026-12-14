"""Tests for the EDA statistics helpers in src/eda.py."""
import numpy as np
import pandas as pd
import pytest

from eda import cramers_v, decline_table, iv_woe, vif, wilson_ci


def test_wilson_ci_contains_rate_and_is_valid_at_zero():
    lo, hi = wilson_ci([0, 10, 50], [135, 100, 100])
    assert lo[0] == pytest.approx(0, abs=1e-9) and 2 < hi[0] < 3.5         # PEN-like 0/135 -> upper bound ~2.8%
    assert lo[1] < 10 < hi[1] and lo[2] < 50 < hi[2]


def test_decline_table_counts_sum_to_n():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=1000), "c": rng.choice(list("abc"), 1000), "y": rng.integers(0, 2, 1000)})
    assert decline_table(df, "c").n.sum() == 1000
    t = decline_table(df, "x", bins=10)
    assert t.n.sum() == 1000 and len(t) == 10
    assert ((t.ci_low <= t.rate) & (t.rate <= t.ci_high)).all()


def test_iv_separator_beats_noise():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    df = pd.DataFrame({"good": y + rng.normal(0, 0.1, 2000), "noise": rng.normal(size=2000), "y": y})
    assert iv_woe(df, "good")[1] > 1.0 > 0.05 > iv_woe(df, "noise")[1]


def test_cramers_v_bounds():
    a = pd.Series(list("ab" * 500))
    assert cramers_v(a, a) == pytest.approx(1.0, abs=0.01)
    rng = np.random.default_rng(2)
    assert cramers_v(a, pd.Series(rng.choice(list("xyz"), 1000))) < 0.1


def test_vif_detects_collinearity():
    rng = np.random.default_rng(3)
    x = rng.normal(size=500)
    v = vif(pd.DataFrame({"x": x, "x2": x + rng.normal(0, 0.01, 500), "z": rng.normal(size=500)}))
    assert v["x"] > 100 and v["z"] < 2
